# Copyright (c) 2026 Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0 as shown at https://oss.oracle.com/licenses/upl/
"""Unit tests for translating OCI errors into the standard model exceptions."""

from typing import Any
from unittest.mock import MagicMock

import langchain_core.exceptions as core_exceptions
import pytest
from oci.exceptions import ServiceError, TransientServiceError

from langchain_oci.chat_models import ChatOCIGenAI
from langchain_oci.common import errors
from langchain_oci.common.async_support import OCIAsyncRequestError
from langchain_oci.common.errors import raise_translated, translate_oci_error

pytestmark = pytest.mark.skipif(
    not hasattr(core_exceptions, "ModelError"),
    reason="langchain-core predates the standard model exceptions",
)

# Error texts returned by OCI Generative AI for inputs larger than the model's
# context window.
OPENAI_OVERFLOW = (
    '{ "error": { "message": "This model\'s maximum context length is 1047576 '
    "tokens. However, your messages resulted in 1400008 tokens. Please reduce "
    'the length of the messages.", "type": "invalid_request_error", "param": '
    '"messages", "code": "context_length_exceeded" } }'
)
OPENAI_INPUT_LIMIT = (
    '{ "error": { "message": "Input tokens exceed the configured limit of 272000 '
    'tokens. Your messages resulted in 1400007 tokens.", "type": '
    '"invalid_request_error", "param": "messages", "code": '
    '"context_length_exceeded" } }'
)
GOOGLE_OVERFLOW = (
    '{ "error": { "code": 400, "message": "The input token count exceeds the '
    'maximum number of tokens allowed (1048576); input token count: 2000025.", '
    '"status": "INVALID_ARGUMENT" } }'
)
COHERE_OVERFLOW = (
    '{"id":"abc","message":"too many tokens: size limit exceeded by 2112516 '
    "tokens. Try using shorter or fewer inputs. The limit for this model is "
    '288000 tokens."}'
)
BAD_PARAMETER = "Invalid 'temperature': Value is greater than maximum: 2.0"


def _service_error(status: int, message: str = "boom", **kwargs: Any) -> ServiceError:
    return ServiceError(
        status, str(status), {"opc-request-id": "req-1"}, message, **kwargs
    )


def _standard(name: str) -> Any:
    """Look up a standard exception by name.

    Looked up dynamically because older supported langchain-core releases do
    not define these classes (this module is skipped there).
    """
    return getattr(core_exceptions, name, None)


@pytest.mark.parametrize(
    ("status", "message", "expected"),
    [
        (400, OPENAI_OVERFLOW, "ContextOverflowError"),
        (400, OPENAI_INPUT_LIMIT, "ContextOverflowError"),
        (400, GOOGLE_OVERFLOW, "ContextOverflowError"),
        (400, COHERE_OVERFLOW, "ContextOverflowError"),
        (400, BAD_PARAMETER, "ModelInvalidRequestError"),
        # Some models answer an oversized input with an empty message.
        (400, "", "ModelInvalidRequestError"),
        (
            401,
            "The required information to complete authentication was not "
            "provided or was incorrect.",
            "ModelAuthenticationError",
        ),
        (403, "forbidden", "ModelPermissionDeniedError"),
        (
            404,
            "Entity with key meta.llama-does-not-exist not found",
            "ModelNotFoundError",
        ),
        (
            404,
            "Authorization failed or requested resource not found.",
            "ModelNotFoundError",
        ),
        (429, "Too many requests", "ModelRateLimitError"),
        (500, "Internal server error", "ModelAPIError"),
        (503, "Service unavailable", "ModelAPIError"),
    ],
)
class TestStatusMapping:
    def test_service_error(self, status: int, message: str, expected: str) -> None:
        original = _service_error(status, message)

        translated = translate_oci_error(original)

        assert isinstance(translated, _standard(expected))
        assert isinstance(translated, _standard("ModelError"))
        # Still the SDK error, so existing handlers keep working.
        assert isinstance(translated, ServiceError)

    def test_async_request_error(
        self, status: int, message: str, expected: str
    ) -> None:
        original = OCIAsyncRequestError(status, message)

        translated = translate_oci_error(original)

        assert isinstance(translated, _standard(expected))
        assert isinstance(translated, OCIAsyncRequestError)
        assert isinstance(translated, RuntimeError)


class TestTranslatedErrors:
    def test_service_error_details_are_preserved(self) -> None:
        original = _service_error(
            429,
            "Too many requests",
            operation_name="chat",
            request_endpoint="POST https://inference.example.com/20231130/actions/chat",
            target_service="generative_ai_inference",
        )

        translated = translate_oci_error(original)

        assert isinstance(translated, ServiceError)
        assert translated.status == 429
        assert translated.code == "429"
        assert translated.message == "Too many requests"
        assert translated.headers == {"opc-request-id": "req-1"}
        assert translated.request_id == "req-1"
        assert translated.operation_name == "chat"
        assert translated.request_endpoint == original.request_endpoint
        assert translated.target_service == "generative_ai_inference"
        assert "Too many requests" in str(translated)

    def test_async_error_details_are_preserved(self) -> None:
        translated = translate_oci_error(OCIAsyncRequestError(400, OPENAI_OVERFLOW))

        assert isinstance(translated, OCIAsyncRequestError)
        assert translated.status == 400
        assert translated.body == OPENAI_OVERFLOW
        assert "status 400" in str(translated)

    def test_nested_openai_error_is_classified_and_kept(self) -> None:
        """OpenAI-style bodies nest the details under "error".

        The SDK then leaves ``code`` and ``message`` unset and merges the body
        into ``args[0]``, so that is where the condition has to be read from.
        """
        body = {
            "error": {
                "message": (
                    "This model's maximum context length is 128000 tokens. "
                    "However, your messages resulted in 150000 tokens."
                ),
                "type": "invalid_request_error",
                "param": "messages",
                "code": "context_length_exceeded",
            }
        }
        original = ServiceError(
            400,
            None,
            {"opc-request-id": "req-1"},
            None,
            operation_name="chat",
            deserialized_data=body,
        )
        assert original.args[0]["error"] == body["error"]

        translated = translate_oci_error(original)

        assert isinstance(translated, _standard("ContextOverflowError"))
        assert isinstance(translated, ServiceError)
        assert translated.status == 400
        assert translated.code is None
        assert translated.message is None
        assert translated.operation_name == "chat"
        # Nothing the SDK reported is dropped.
        assert translated.args == original.args
        assert translated.args[0]["error"]["code"] == "context_length_exceeded"
        assert str(translated) == str(original)

    def test_nested_error_without_an_overflow_is_an_invalid_request(self) -> None:
        original = ServiceError(
            400,
            None,
            {},
            None,
            deserialized_data={
                "error": {
                    "message": "Unsupported value: 'temperature' does not support 2.5",
                    "type": "invalid_request_error",
                    "param": "temperature",
                    "code": "unsupported_value",
                }
            },
        )

        translated = translate_oci_error(original)

        assert isinstance(translated, _standard("ModelInvalidRequestError"))
        assert translated.args == original.args

    def test_nested_error_as_a_string_is_read(self) -> None:
        original = ServiceError(
            400, None, {}, None, deserialized_data={"error": OPENAI_INPUT_LIMIT}
        )

        assert isinstance(
            translate_oci_error(original), _standard("ContextOverflowError")
        )

    @pytest.mark.parametrize("status", [429, 500, 503])
    def test_transient_service_error_stays_transient(self, status: int) -> None:
        """The SDK raises this subtype when its circuit breaker counts a
        failure as transient; callers catching it for their own retry policy
        must still see the translated error."""
        original = TransientServiceError(
            status, "x", {"opc-request-id": "req-1"}, "later", operation_name="chat"
        )

        translated = translate_oci_error(original)

        assert isinstance(translated, TransientServiceError)
        assert isinstance(translated, ServiceError)
        assert isinstance(translated, _standard("ModelError"))
        assert translated.operation_name == "chat"
        assert translated.request_id == "req-1"
        assert translated.args == original.args
        assert type(translated).__name__.startswith("OCITransient")

        with pytest.raises(TransientServiceError):
            raise translated
        with pytest.raises(_standard("ModelError")):
            raise translated

    def test_plain_service_error_does_not_become_transient(self) -> None:
        translated = translate_oci_error(_service_error(429))

        assert isinstance(translated, ServiceError)
        assert not isinstance(translated, TransientServiceError)

    @pytest.mark.parametrize(
        ("status", "retryable"),
        [(400, False), (401, False), (404, False), (429, True), (500, True)],
    )
    def test_retryability_follows_the_standard_exception(
        self, status: int, retryable: bool
    ) -> None:
        translated = translate_oci_error(_service_error(status))

        assert getattr(translated, "is_retryable") is retryable

    def test_class_names_identify_the_condition(self) -> None:
        sync_error = translate_oci_error(_service_error(429))
        async_error = translate_oci_error(OCIAsyncRequestError(429, "slow down"))

        assert type(sync_error).__name__ == "OCIModelRateLimitError"
        assert type(async_error).__name__ == "OCIAsyncModelRateLimitError"
        # The same condition always yields the same class.
        assert type(translate_oci_error(_service_error(429))) is type(sync_error)

    def test_translation_is_idempotent(self) -> None:
        translated = translate_oci_error(_service_error(500))

        assert translate_oci_error(translated) is translated

    @pytest.mark.parametrize("status", [302, 409, 412, None, "400"])
    def test_statuses_without_a_standard_error_are_left_alone(
        self, status: Any
    ) -> None:
        original = ServiceError(status, "x", {}, "message")

        assert translate_oci_error(original) is original

    def test_other_exceptions_are_left_alone(self) -> None:
        original = ValueError("not an OCI error")

        assert translate_oci_error(original) is original

    def test_older_langchain_core_keeps_the_original_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(errors, "_standard_error", lambda name: None)
        original = _service_error(429)

        assert translate_oci_error(original) is original


class TestRaiseTranslated:
    def test_raises_the_translated_error_chained_to_the_original(self) -> None:
        original = _service_error(429)

        with pytest.raises(_standard("ModelRateLimitError")) as exc_info:
            try:
                raise original
            except ServiceError as e:
                raise_translated(e)

        assert exc_info.value.__cause__ is original

    def test_reraises_an_untranslatable_error_unchanged(self) -> None:
        original = ServiceError(409, "IncorrectState", {}, "conflict")

        with pytest.raises(ServiceError) as exc_info:
            try:
                raise original
            except ServiceError as e:
                raise_translated(e)

        assert exc_info.value is original
        assert original.__cause__ is None


class TestChatModel:
    def _llm(self, error: Exception) -> ChatOCIGenAI:
        client = MagicMock()
        client.chat.side_effect = error
        return ChatOCIGenAI(model_id="meta.llama-3.3-70b-instruct", client=client)

    def test_invoke_raises_the_standard_error(self) -> None:
        llm = self._llm(_service_error(400, OPENAI_OVERFLOW))

        with pytest.raises(_standard("ContextOverflowError")) as exc_info:
            llm.invoke("hello")

        assert isinstance(exc_info.value, ServiceError)
        assert exc_info.value.status == 400

    def test_stream_raises_the_standard_error(self) -> None:
        llm = self._llm(_service_error(429, "Too many requests"))

        with pytest.raises(_standard("ModelRateLimitError")):
            list(llm.stream("hello"))

    def test_existing_service_error_handlers_still_catch_it(self) -> None:
        llm = self._llm(_service_error(404, "Entity with key x not found"))

        with pytest.raises(ServiceError) as exc_info:
            llm.invoke("hello")

        assert isinstance(exc_info.value, _standard("ModelNotFoundError"))

    def test_existing_transient_error_handlers_still_catch_it(self) -> None:
        llm = self._llm(TransientServiceError(429, "429", {}, "Too many requests"))

        with pytest.raises(TransientServiceError) as exc_info:
            llm.invoke("hello")

        assert isinstance(exc_info.value, _standard("ModelRateLimitError"))
        assert exc_info.value.status == 429

    def test_invoke_classifies_a_nested_openai_overflow(self) -> None:
        llm = self._llm(
            ServiceError(
                400,
                None,
                {},
                None,
                deserialized_data={
                    "error": {
                        "message": "Input tokens exceed the configured limit",
                        "code": "context_length_exceeded",
                    }
                },
            )
        )

        with pytest.raises(_standard("ContextOverflowError")) as exc_info:
            llm.invoke("hello")

        assert exc_info.value.args[0]["error"]["code"] == "context_length_exceeded"


# --- review round 2 ---------------------------------------------------------

# A request to an endpoint whose URL happens to contain an overflow marker.
# Only the service's own code/message may decide the classification.
MISLEADING_ENDPOINT = (
    "https://inference.generativeai.us-chicago-1.oci.oraclecloud.com"
    "/20231130/actions/chat?trace=context_length_exceeded"
)


def _misleading_bad_parameter_error() -> ServiceError:
    return ServiceError(
        400,
        "InvalidParameter",
        {"opc-request-id": "req-1"},
        BAD_PARAMETER,
        operation_name="chat",
        request_endpoint=MISLEADING_ENDPOINT,
        target_service="generative_ai_inference",
    )


class _TenantTransientError(TransientServiceError):
    """A custom transient error with a constructor argument of its own."""

    def __init__(
        self, status: int, code: str, headers: dict, message: str, tenant: str
    ) -> None:
        super().__init__(status, code, headers, message)
        self.tenant = tenant


class TestTransportParity:
    def test_request_metadata_is_not_read_on_the_sync_path(self) -> None:
        translated = translate_oci_error(_misleading_bad_parameter_error())
        assert isinstance(translated, _standard("ModelInvalidRequestError"))
        assert not isinstance(translated, _standard("ContextOverflowError"))

    def test_request_metadata_is_not_read_on_the_async_path(self) -> None:
        """The native async transport serialises the whole ServiceError."""
        from langchain_oci.common.async_support import _service_error_body

        error = _misleading_bad_parameter_error()
        body = _service_error_body(error)
        assert "context_length_exceeded" in body  # the endpoint is in there

        translated = translate_oci_error(OCIAsyncRequestError(400, body))
        assert isinstance(translated, _standard("ModelInvalidRequestError"))
        assert not isinstance(translated, _standard("ContextOverflowError"))

    @pytest.mark.parametrize(
        ("message", "expected"),
        [
            (OPENAI_OVERFLOW, "ContextOverflowError"),
            (GOOGLE_OVERFLOW, "ContextOverflowError"),
            (COHERE_OVERFLOW, "ContextOverflowError"),
            (BAD_PARAMETER, "ModelInvalidRequestError"),
        ],
    )
    def test_both_transports_classify_the_same_error_alike(
        self, message: str, expected: str
    ) -> None:
        from langchain_oci.common.async_support import _service_error_body

        error = _service_error(400, message, request_endpoint=MISLEADING_ENDPOINT)
        sync_translated = translate_oci_error(error)
        async_translated = translate_oci_error(
            OCIAsyncRequestError(400, _service_error_body(error))
        )
        assert isinstance(sync_translated, _standard(expected))
        assert isinstance(async_translated, _standard(expected))

    def test_nested_error_in_a_serialised_body_is_read(self) -> None:
        from langchain_oci.common.async_support import _service_error_body

        error = ServiceError(
            400,
            None,
            {},
            None,
            request_endpoint=MISLEADING_ENDPOINT,
            deserialized_data={
                "error": {
                    "message": "Input tokens exceed the configured limit",
                    "code": "context_length_exceeded",
                }
            },
        )
        translated = translate_oci_error(
            OCIAsyncRequestError(400, _service_error_body(error))
        )
        assert isinstance(translated, _standard("ContextOverflowError"))

    def test_a_body_that_is_not_json_is_read_as_text(self) -> None:
        translated = translate_oci_error(
            OCIAsyncRequestError(400, "too many tokens: size limit exceeded")
        )
        assert isinstance(translated, _standard("ContextOverflowError"))

    def test_a_json_body_without_an_overflow_is_an_invalid_request(self) -> None:
        translated = translate_oci_error(
            OCIAsyncRequestError(400, '{"code": "400", "message": "bad temperature"}')
        )
        assert isinstance(translated, _standard("ModelInvalidRequestError"))


class TestCustomSubtypes:
    def test_a_subtype_with_its_own_constructor_is_translated(self) -> None:
        error = _TenantTransientError(429, "429", {}, "Too many requests", "acme")

        translated = translate_oci_error(error)

        assert isinstance(translated, _TenantTransientError)
        assert isinstance(translated, _standard("ModelRateLimitError"))
        assert translated.tenant == "acme"  # type: ignore[attr-defined]
        assert translated.status == 429  # type: ignore[attr-defined]
        assert translated.args == error.args
        assert str(translated) == str(error)

    def test_the_original_state_is_kept_for_the_sdk_type(self) -> None:
        error = _misleading_bad_parameter_error()
        translated = translate_oci_error(error)
        for name in (
            "status",
            "code",
            "headers",
            "message",
            "operation_name",
            "request_endpoint",
            "target_service",
            "request_id",
        ):
            assert getattr(translated, name) == getattr(error, name), name
        assert str(translated) == str(error)

    def test_an_untranslatable_subtype_propagates_unchanged(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        error = _TenantTransientError(429, "429", {}, "Too many requests", "acme")
        monkeypatch.setattr(errors, "_clone_as", lambda *_: None)

        assert translate_oci_error(error) is error


def _async_llm(monkeypatch: pytest.MonkeyPatch, error: Exception) -> ChatOCIGenAI:
    """A chat model whose async transport raises ``error`` like the native client."""
    from langchain_oci.common import async_support

    def fake_chat_async(self: Any, *args: Any, **kwargs: Any) -> Any:
        async def gen() -> Any:
            if isinstance(error, ServiceError):
                raise OCIAsyncRequestError(
                    error.status, async_support._service_error_body(error)
                ) from error
            raise error
            yield  # pragma: no cover - makes this an async generator

        return gen()

    monkeypatch.setattr(async_support.OCIAsyncClient, "chat_async", fake_chat_async)
    client = MagicMock()
    client.base_client.signer = MagicMock()
    client.base_client.config = {}
    client.base_client.sanitize_for_serialization = lambda obj: {}
    return ChatOCIGenAI(
        model_id="meta.llama-3.3-70b-instruct",
        client=client,
        service_endpoint="https://example.invalid",
    )


class TestChatModelAsync:
    async def test_ainvoke_does_not_read_request_metadata(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        llm = _async_llm(monkeypatch, _misleading_bad_parameter_error())

        with pytest.raises(_standard("ModelInvalidRequestError")) as exc_info:
            await llm.ainvoke("hello")

        assert not isinstance(exc_info.value, _standard("ContextOverflowError"))
        assert isinstance(exc_info.value, OCIAsyncRequestError)
        assert exc_info.value.status == 400

    async def test_astream_does_not_read_request_metadata(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        llm = _async_llm(monkeypatch, _misleading_bad_parameter_error())

        with pytest.raises(_standard("ModelInvalidRequestError")) as exc_info:
            async for _ in llm.astream("hello"):
                pass

        assert not isinstance(exc_info.value, _standard("ContextOverflowError"))

    async def test_ainvoke_classifies_a_real_overflow(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        llm = _async_llm(
            monkeypatch,
            _service_error(400, OPENAI_OVERFLOW, request_endpoint=MISLEADING_ENDPOINT),
        )

        with pytest.raises(_standard("ContextOverflowError")):
            await llm.ainvoke("hello")


class TestChatModelCustomSubtype:
    def _llm(self, error: Exception) -> ChatOCIGenAI:
        client = MagicMock()
        client.chat.side_effect = error
        return ChatOCIGenAI(model_id="meta.llama-3.3-70b-instruct", client=client)

    def test_invoke_keeps_a_custom_transient_subtype(self) -> None:
        llm = self._llm(
            _TenantTransientError(429, "429", {}, "Too many requests", "acme")
        )

        with pytest.raises(_TenantTransientError) as exc_info:
            llm.invoke("hello")

        assert isinstance(exc_info.value, _standard("ModelRateLimitError"))
        assert exc_info.value.tenant == "acme"
        assert exc_info.value.status == 429

    def test_stream_keeps_a_custom_transient_subtype(self) -> None:
        llm = self._llm(
            _TenantTransientError(503, "503", {}, "Service unavailable", "acme")
        )

        with pytest.raises(_TenantTransientError) as exc_info:
            list(llm.stream("hello"))

        assert isinstance(exc_info.value, _standard("ModelAPIError"))
