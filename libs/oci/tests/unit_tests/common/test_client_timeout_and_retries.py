# Copyright (c) 2026 Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0 as shown at https://oss.oracle.com/licenses/upl/
"""Unit tests for the ``timeout`` and ``max_retries`` client settings."""

import json
from typing import Any, Dict, Optional
from unittest.mock import MagicMock, patch

import oci
import pytest
from oci.exceptions import ServiceError

from langchain_oci.chat_models import ChatOCIGenAI
from langchain_oci.common import async_support
from langchain_oci.common.async_support import (
    OCIAsyncClient,
    OCIAsyncRequestError,
    sync_client_retry_strategy,
    sync_client_timeout,
)
from langchain_oci.common.auth import (
    _resolve_retry_strategy,
    _resolve_timeout,
    create_oci_client_kwargs,
)


def _max_attempts(strategy: Any) -> Optional[int]:
    for checker in strategy.checkers.checkers:
        if hasattr(checker, "max_attempts"):
            return checker.max_attempts
    return None


def _client_kwargs(**kwargs: Any) -> Dict[str, Any]:
    with patch("oci.config.from_file", return_value={}):
        return create_oci_client_kwargs(auth_type="API_KEY", **kwargs)


class TestResolveRetryStrategy:
    def test_none_keeps_the_sdk_default(self) -> None:
        assert _resolve_retry_strategy(None) is oci.retry.DEFAULT_RETRY_STRATEGY

    def test_zero_disables_retries(self) -> None:
        assert isinstance(_resolve_retry_strategy(0), oci.retry.NoneRetryStrategy)

    @pytest.mark.parametrize("max_retries", [1, 2, 5])
    def test_counts_retries_after_the_first_attempt(self, max_retries: int) -> None:
        strategy = _resolve_retry_strategy(max_retries)

        assert _max_attempts(strategy) == max_retries + 1

    def test_retries_the_same_errors_as_the_sdk_default(self) -> None:
        def service_checker(strategy: Any) -> Dict[str, Any]:
            return next(
                vars(checker)
                for checker in strategy.checkers.checkers
                if hasattr(checker, "service_error_retry_config")
            )

        assert service_checker(_resolve_retry_strategy(2)) == service_checker(
            oci.retry.DEFAULT_RETRY_STRATEGY
        )

    @pytest.mark.parametrize("max_retries", [-1, 1.5, "3", True])
    def test_rejects_invalid_values(self, max_retries: Any) -> None:
        with pytest.raises(ValueError, match="max_retries"):
            _resolve_retry_strategy(max_retries)


class TestCreateClientKwargs:
    def test_defaults_are_unchanged(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("OCI_REQUEST_TIMEOUT", raising=False)

        kwargs = _client_kwargs()

        assert kwargs["timeout"] == (10, 240)
        assert kwargs["retry_strategy"] is oci.retry.DEFAULT_RETRY_STRATEGY

    def test_timeout_and_max_retries_are_applied(self) -> None:
        kwargs = _client_kwargs(timeout=30, max_retries=2)

        assert kwargs["timeout"] == (10, 30)
        assert _max_attempts(kwargs["retry_strategy"]) == 3

    def test_connect_and_read_timeout_tuple(self) -> None:
        assert _client_kwargs(timeout=(5, 60))["timeout"] == (5, 60)

    @pytest.mark.parametrize(
        ("timeout", "expected"),
        [(0.5, (10, 0.5)), (2.5, (10, 2.5)), ((0.25, 1.5), (0.25, 1.5))],
    )
    def test_fractional_seconds_are_kept(self, timeout: Any, expected: Any) -> None:
        """urllib3 accepts a 0.5s read timeout; it must not become 0."""
        assert _client_kwargs(timeout=timeout)["timeout"] == expected

    def test_env_timeout_keeps_fractional_seconds(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OCI_REQUEST_TIMEOUT", "0.5")
        assert _client_kwargs()["timeout"] == (10, 0.5)
        monkeypatch.setenv("OCI_REQUEST_TIMEOUT", "90")
        assert _client_kwargs()["timeout"] == (10, 90)

    @pytest.mark.parametrize("timeout", [0, -1, 0.0, (0, 60), (10, -0.5), "30", True])
    def test_rejects_non_positive_and_non_numeric_timeouts(self, timeout: Any) -> None:
        with pytest.raises(ValueError, match="timeout"):
            _client_kwargs(timeout=timeout)

    def test_rejects_a_timeout_tuple_of_the_wrong_size(self) -> None:
        with pytest.raises(ValueError, match="connect_timeout, read_timeout"):
            _client_kwargs(timeout=(10, 20, 30))

    def test_rejects_a_non_numeric_env_timeout(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OCI_REQUEST_TIMEOUT", "soon")
        with pytest.raises(ValueError, match="OCI_REQUEST_TIMEOUT"):
            _client_kwargs()


class TestChatModelConstructor:
    def _build(self, **kwargs: Any) -> Dict[str, Any]:
        with patch("oci.config.from_file", return_value={}):
            with patch(
                "oci.generative_ai_inference.GenerativeAiInferenceClient"
            ) as client_cls:
                ChatOCIGenAI(
                    model_id="meta.llama-3.3-70b-instruct",
                    compartment_id="ocid1.compartment.oc1..example",
                    service_endpoint="https://inference.example.com",
                    **kwargs,
                )
        return dict(client_cls.call_args.kwargs)

    def test_passes_timeout_and_max_retries_to_the_client(self) -> None:
        client_kwargs = self._build(timeout=45, max_retries=1)

        assert client_kwargs["timeout"] == (10, 45)
        assert _max_attempts(client_kwargs["retry_strategy"]) == 2

    def test_subsecond_timeout_reaches_the_client(self) -> None:
        client_kwargs = self._build(timeout=0.5)

        assert client_kwargs["timeout"] == (10, 0.5)

    def test_zero_timeout_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="greater than 0"):
            self._build(timeout=0)

    def test_max_retries_zero_disables_retries(self) -> None:
        client_kwargs = self._build(max_retries=0)

        assert isinstance(client_kwargs["retry_strategy"], oci.retry.NoneRetryStrategy)

    def test_unset_keeps_the_existing_defaults(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("OCI_REQUEST_TIMEOUT", raising=False)

        client_kwargs = self._build()

        assert client_kwargs["timeout"] == (10, 240)
        assert client_kwargs["retry_strategy"] is oci.retry.DEFAULT_RETRY_STRATEGY

    def test_invalid_max_retries_is_reported(self) -> None:
        with pytest.raises(ValueError, match="max_retries"):
            self._build(max_retries=-1)

    def test_fields_are_accepted_with_an_injected_client(self) -> None:
        llm = ChatOCIGenAI(
            model_id="meta.llama-3.3-70b-instruct",
            client=MagicMock(),
            timeout=(5, 20),
            max_retries=3,
        )

        assert llm.timeout == (5, 20)
        assert llm.max_retries == 3


ENDPOINT = "https://inference.generativeai.us-chicago-1.oci.oraclecloud.com"


class TestSyncClientTimeout:
    """The async client takes the sync client's timeout when it is a real one."""

    @pytest.mark.parametrize("timeout", [30, 0.5, (5, 60), (0.25, 1.5)])
    def test_numbers_and_pairs_are_forwarded(self, timeout: Any) -> None:
        client = MagicMock()
        client.base_client.timeout = timeout

        assert async_support.sync_client_timeout(client) == timeout

    @pytest.mark.parametrize(
        "timeout", [MagicMock(), None, "30", (10,), (10, "60"), True, object()]
    )
    def test_anything_else_keeps_the_default(self, timeout: Any) -> None:
        client = MagicMock()
        client.base_client.timeout = timeout

        assert async_support.sync_client_timeout(client) is None

    def test_a_client_without_base_client_keeps_the_default(self) -> None:
        assert async_support.sync_client_timeout(object()) is None

    def test_the_chat_model_forwards_a_subsecond_timeout(self) -> None:
        client = MagicMock()
        client.base_client.timeout = (10, 0.5)
        llm = ChatOCIGenAI(
            model_id="meta.llama-3.3-70b-instruct",
            service_endpoint=ENDPOINT,
            client=client,
        )

        with patch.object(async_support, "_load_native_async_client_cls", lambda: None):
            assert llm._async_client.timeout == (10, 0.5)


def _throttled() -> ServiceError:
    return ServiceError(
        status=429, code="TooManyRequests", headers={}, message="slow down"
    )


class TestAsyncClientRetries:
    """``max_retries`` has to reach the async client, not only the sync one."""

    def test_sync_strategy_is_passed_to_the_native_client(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        built: Dict[str, Any] = {}

        class FakeNative:
            def __init__(self, config: Dict[str, Any], **kwargs: Any):
                built.update(kwargs)

        monkeypatch.setattr(
            async_support, "_load_native_async_client_cls", lambda: FakeNative
        )
        strategy = _resolve_retry_strategy(2)
        OCIAsyncClient(
            service_endpoint=ENDPOINT, signer=MagicMock(), retry_strategy=strategy
        )
        assert built["retry_strategy"] is strategy

        built.clear()
        OCIAsyncClient(service_endpoint=ENDPOINT, signer=MagicMock())
        assert "retry_strategy" not in built

    def test_only_sdk_strategies_are_taken_from_the_sync_client(self) -> None:
        strategy = _resolve_retry_strategy(0)
        assert sync_client_retry_strategy(MagicMock(retry_strategy=strategy)) is (
            strategy
        )
        # A mocked client's attribute is not a strategy the SDK can run.
        assert sync_client_retry_strategy(MagicMock()) is None
        assert sync_client_retry_strategy(object()) is None

    @pytest.mark.parametrize("build", ["chat", "llm", "embeddings", "rerank"])
    def test_models_forward_the_sync_strategy(
        self, build: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from langchain_oci import OCIGenAI, OCIGenAIEmbeddings, OCIGenAIRerank

        built: Dict[str, Any] = {}

        class FakeNative:
            def __init__(self, config: Dict[str, Any], **kwargs: Any):
                built.update(kwargs)

        monkeypatch.setattr(
            async_support, "_load_native_async_client_cls", lambda: FakeNative
        )
        strategy = _resolve_retry_strategy(0)
        sync_client = MagicMock(retry_strategy=strategy)
        sync_client.base_client.config = {}
        sync_client.base_client.timeout = (5, 60)
        common: Dict[str, Any] = {
            "client": sync_client,
            "service_endpoint": ENDPOINT,
            "compartment_id": "ocid1.compartment.oc1..example",
        }
        model: Any
        if build == "chat":
            model = ChatOCIGenAI(model_id="meta.llama-3.3-70b-instruct", **common)
        elif build == "llm":
            model = OCIGenAI(model_id="cohere.command", **common)
        elif build == "embeddings":
            model = OCIGenAIEmbeddings(model_id="cohere.embed-v4.0", **common)
        else:
            model = OCIGenAIRerank(model_id="cohere.rerank-v3.5", **common)

        model._async_client

        assert built["retry_strategy"] is strategy
        assert built["timeout"] == (5, 60)

    @pytest.mark.parametrize(
        ("max_retries", "expected_requests"), [(0, 1), (2, 3), (None, 8)]
    )
    @pytest.mark.parametrize("stream", [False, True])
    async def test_request_count_on_a_retryable_429(
        self,
        max_retries: Optional[int],
        expected_requests: int,
        stream: bool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Counts the requests the real native client sends on a 429."""
        if async_support._load_native_async_client_cls() is None:
            pytest.skip("installed oci SDK has no native async client")
        monkeypatch.setattr("time.sleep", lambda seconds: None)

        client = OCIAsyncClient(
            service_endpoint=ENDPOINT,
            # A signer type the SDK accepts without a config file.
            signer=MagicMock(
                spec=oci.auth.signers.InstancePrincipalsSecurityTokenSigner
            ),
            config={"region": "us-chicago-1"},
            retry_strategy=_resolve_retry_strategy(max_retries),
        )
        assert client._native is not None, "native client was not constructed"
        requests_sent = 0

        async def send(self: Any, *args: Any, **kwargs: Any) -> Any:
            nonlocal requests_sent
            requests_sent += 1
            raise _throttled()

        # The SDK class uses __slots__, so the stub goes on the class.
        monkeypatch.setattr(
            type(client._native.async_base_client), "_call_with_circuit_breaker", send
        )

        with pytest.raises(OCIAsyncRequestError) as raised:
            async for _ in client.chat_async("c", {}, {}, stream=stream):
                pass
        await client.close()

        assert raised.value.status == 429
        assert requests_sent == expected_requests


class TestAsyncFallbackTimeout:
    """The aiohttp fallback keeps connect and read limits apart."""

    @pytest.fixture
    def client(self, monkeypatch: pytest.MonkeyPatch) -> OCIAsyncClient:
        monkeypatch.setattr(
            async_support, "_load_native_async_client_cls", lambda: None
        )
        return OCIAsyncClient(
            service_endpoint=ENDPOINT, signer=MagicMock(), timeout=(5, 60)
        )

    def test_tuple_maps_to_connect_and_socket_read_limits(
        self, client: OCIAsyncClient
    ) -> None:
        timeout = client._fallback_timeout(None)

        assert timeout.sock_connect == 5
        assert timeout.connect == 5
        assert timeout.sock_read == 60
        # No whole-request deadline: a stream that keeps delivering chunks
        # for longer than the read timeout must not be cut off.
        assert timeout.total is None

    def test_per_call_timeout_replaces_the_read_limit_only(
        self, client: OCIAsyncClient
    ) -> None:
        timeout = client._fallback_timeout(120)

        assert (timeout.sock_connect, timeout.sock_read) == (5, 120)
        assert timeout.total is None

    def test_fractional_seconds_are_kept(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            async_support, "_load_native_async_client_cls", lambda: None
        )
        client = OCIAsyncClient(
            service_endpoint=ENDPOINT, signer=MagicMock(), timeout=0.5
        )

        assert client.timeout == (10, 0.5)
        assert client._fallback_timeout(None).sock_read == 0.5
        assert client._fallback_timeout(0.25).sock_read == 0.25

    @pytest.mark.parametrize("stream", [False, True])
    async def test_request_is_sent_with_the_split_limits(
        self, stream: bool, client: OCIAsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sent: Dict[str, Any] = {}

        class FakeResponse:
            status = 200
            content = MagicMock()

            async def __aenter__(self) -> "FakeResponse":
                return self

            async def __aexit__(self, *exc: Any) -> None:
                return None

            async def json(self) -> Dict[str, Any]:
                return {"ok": True}

        class FakeSession:
            def request(self, method: str, url: str, **kwargs: Any) -> FakeResponse:
                sent.update(kwargs)
                return FakeResponse()

        async def get_session() -> FakeSession:
            return FakeSession()

        async def no_events(content: Any) -> Any:
            return
            yield  # pragma: no cover

        monkeypatch.setattr(client, "_get_session", get_session)
        monkeypatch.setattr(client, "_parse_sse_async", no_events)
        monkeypatch.setattr(client, "_sign_headers", lambda *a, **k: {})

        async for _ in client.chat_async("c", {}, {}, stream=stream):
            pass

        timeout = sent["timeout"]
        assert (timeout.total, timeout.sock_connect, timeout.sock_read) == (None, 5, 60)


def _mock_client() -> MagicMock:
    """A stand-in SDK client with the attributes the async client reads."""
    client = MagicMock()
    client.base_client.signer = MagicMock()
    client.base_client.config = {}
    client.base_client.timeout = MagicMock()  # not a usable timeout
    client.retry_strategy = None
    return client


# --- review round 2 ---------------------------------------------------------


class TestFiniteTimeouts:
    @pytest.mark.parametrize(
        "timeout",
        [
            float("nan"),
            float("inf"),
            float("-inf"),
            (float("nan"), 5),
            (5, float("inf")),
        ],
    )
    def test_constructor_values_must_be_finite(self, timeout: Any) -> None:
        with pytest.raises(ValueError, match="finite"):
            _resolve_timeout(timeout)

    @pytest.mark.parametrize("value", ["nan", "inf", "-inf", "Infinity"])
    def test_env_values_must_be_finite(
        self, monkeypatch: pytest.MonkeyPatch, value: str
    ) -> None:
        monkeypatch.setenv("OCI_REQUEST_TIMEOUT", value)
        with pytest.raises(ValueError, match="finite"):
            _resolve_timeout(None)

    def test_inherited_pairs_must_be_finite_too(self) -> None:
        from langchain_oci.common.auth import _resolve_client_timeout

        with pytest.raises(ValueError, match="finite"):
            _resolve_client_timeout((float("inf"), None))


class TestInheritedUnboundedTimeouts:
    """A client built with ``(0.5, None)`` keeps its unlimited read."""

    @pytest.mark.parametrize("timeout", [(0.5, None), (None, 30), (None, 0.25)])
    def test_pairs_with_none_are_forwarded_from_the_client(self, timeout: Any) -> None:
        client = MagicMock()
        client.base_client.timeout = timeout
        assert sync_client_timeout(client) == timeout

    def test_a_fully_unbounded_pair_keeps_the_default(self) -> None:
        client = MagicMock()
        client.base_client.timeout = (None, None)
        assert sync_client_timeout(client) is None

    def test_the_async_client_keeps_the_none_entry(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("OCI_REQUEST_TIMEOUT", raising=False)
        client = _mock_client()
        client.base_client.timeout = (0.5, None)
        llm = ChatOCIGenAI(
            model_id="meta.llama-3.3-70b-instruct",
            client=client,
            service_endpoint=ENDPOINT,
        )
        assert llm._async_client.timeout == (0.5, None)

    def test_the_fallback_transport_reads_none_as_no_limit(self) -> None:
        from langchain_oci.common.async_support import OCIAsyncClient

        async_client = OCIAsyncClient(ENDPOINT, signer=MagicMock(), timeout=(0.5, None))
        limits = async_client._fallback_timeout(None)
        assert (limits.connect, limits.sock_read) == (0.5, None)

    def test_the_constructor_argument_still_rejects_none_entries(self) -> None:
        with pytest.raises(ValueError, match="read timeout must be a number"):
            _resolve_timeout((0.5, None))  # type: ignore[arg-type]


def _http_response(status: int, body: Any, headers: Any = None) -> Any:
    """A minimal stand-in for ``requests.Response``."""
    import requests

    response = MagicMock()
    response.status_code = status
    response.headers = headers or {"opc-request-id": "req-1"}
    response.json.return_value = body
    response.text = json.dumps(body)
    response.reason = "error" if status >= 400 else "OK"
    response.encoding = None
    if status >= 400:
        response.raise_for_status.side_effect = requests.HTTPError(
            f"{status}", response=response
        )
    else:
        response.raise_for_status.return_value = None
        response.iter_lines.return_value = iter([])
    return response


_RESPONSES_OK = {
    "model": "openai.gpt-6.2",
    "output": [{"content": [{"type": "output_text", "text": "ok"}]}],
    "usage": {"input_tokens": 1, "output_tokens": 1},
}


def _responses_llm(client: Any, **kwargs: Any) -> ChatOCIGenAI:
    return ChatOCIGenAI(
        model_id="openai.gpt-6.2",
        client=client,
        service_endpoint=ENDPOINT,
        compartment_id="ocid1.compartment.oc1..test",
        use_responses_api=True,
        **kwargs,
    )


class TestResponsesApiTransport:
    """The REST path honours the same timeout and retry contract as the SDK."""

    @pytest.fixture(autouse=True)
    def _no_backoff(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import time

        monkeypatch.setattr(time, "sleep", lambda *_: None)
        monkeypatch.delenv("OCI_REQUEST_TIMEOUT", raising=False)

    def test_uses_the_injected_clients_timeout_not_the_field(self) -> None:
        import oci

        client = _mock_client()
        client.base_client.timeout = (0.5, 30)
        client.retry_strategy = oci.retry.NoneRetryStrategy()
        llm = _responses_llm(client, timeout=5)

        with patch(
            "requests.post", return_value=_http_response(200, _RESPONSES_OK)
        ) as post:
            llm.invoke("hi")

        assert post.call_args.kwargs["timeout"] == (0.5, 30)

    def test_keeps_a_none_entry_from_the_client(self) -> None:
        client = _mock_client()
        client.base_client.timeout = (0.5, None)
        llm = _responses_llm(client)

        with patch(
            "requests.post", return_value=_http_response(200, _RESPONSES_OK)
        ) as post:
            llm.invoke("hi")

        assert post.call_args.kwargs["timeout"] == (0.5, None)

    def test_a_client_without_a_usable_timeout_gets_the_default(self) -> None:
        llm = _responses_llm(_mock_client())

        with patch(
            "requests.post", return_value=_http_response(200, _RESPONSES_OK)
        ) as post:
            llm.invoke("hi")

        assert post.call_args.kwargs["timeout"] == (10, 240)

    def test_retries_a_429_as_many_times_as_the_client_strategy_allows(self) -> None:
        client = _mock_client()
        client.retry_strategy = _resolve_retry_strategy(2)
        llm = _responses_llm(client)
        throttled = _http_response(429, {"code": "TooManyRequests", "message": "slow"})

        with patch("requests.post", return_value=throttled) as post:
            with pytest.raises(ServiceError) as exc_info:
                llm.invoke("hi")

        assert post.call_count == 3
        assert exc_info.value.status == 429
        assert exc_info.value.code == "TooManyRequests"
        assert exc_info.value.message == "slow"

    def test_recovers_when_a_retry_succeeds(self) -> None:
        client = _mock_client()
        client.retry_strategy = _resolve_retry_strategy(2)
        llm = _responses_llm(client)
        throttled = _http_response(429, {"code": "TooManyRequests", "message": "slow"})

        with patch(
            "requests.post", side_effect=[throttled, _http_response(200, _RESPONSES_OK)]
        ) as post:
            result = llm.invoke("hi")

        assert result.content == "ok"
        assert post.call_count == 2

    def test_max_retries_zero_sends_once(self) -> None:
        import oci

        client = _mock_client()
        client.retry_strategy = oci.retry.NoneRetryStrategy()
        llm = _responses_llm(client)
        throttled = _http_response(429, {"code": "TooManyRequests", "message": "slow"})

        with patch("requests.post", return_value=throttled) as post:
            with pytest.raises(ServiceError):
                llm.invoke("hi")

        assert post.call_count == 1

    def test_a_400_is_not_retried_and_keeps_the_nested_message(self) -> None:
        client = _mock_client()
        client.retry_strategy = _resolve_retry_strategy(3)
        llm = _responses_llm(client)
        body = {"error": {"message": "Invalid 'temperature'", "code": "invalid_value"}}

        with patch("requests.post", return_value=_http_response(400, body)) as post:
            with pytest.raises(ServiceError) as exc_info:
                llm.invoke("hi")

        assert post.call_count == 1
        assert exc_info.value.status == 400
        assert exc_info.value.code == "invalid_value"
        assert exc_info.value.message == "Invalid 'temperature'"
        assert exc_info.value.args[0]["error"]["code"] == "invalid_value"

    def test_streaming_retries_the_same_way(self) -> None:
        client = _mock_client()
        client.retry_strategy = _resolve_retry_strategy(1)
        llm = _responses_llm(client)
        throttled = _http_response(503, {"code": "Unavailable", "message": "later"})

        with patch("requests.post", return_value=throttled) as post:
            with pytest.raises(ServiceError) as exc_info:
                list(llm.stream("hi"))

        assert post.call_count == 2
        assert exc_info.value.status == 503
