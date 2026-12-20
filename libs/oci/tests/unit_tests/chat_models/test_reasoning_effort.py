# Copyright (c) 2026 Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0 as shown at https://oss.oracle.com/licenses/upl/

"""Unit tests for ``reasoning_effort`` as a first-class ChatOCIGenAI parameter.

LangChain chat models take ``reasoning_effort="low"``; the OCI SDK only
accepts the upper-case constants, so the value is normalised before the
request is built, on both the Chat API and the Responses API transports.
"""

from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import HumanMessage

from langchain_oci.chat_models import ChatOCIGenAI

OPENAI = "openai.gpt-5"
XAI = "xai.grok-4-fast-reasoning"
META = "meta.llama-3.3-70b-instruct"
COHERE = "cohere.command-r-plus-08-2024"


def _llm(model_id: str = OPENAI, **kwargs: Any) -> ChatOCIGenAI:
    client = MagicMock()
    client.base_client.sanitize_for_serialization = _serialize
    return ChatOCIGenAI(model_id=model_id, client=client, **kwargs)


def _serialize(obj: Any) -> Any:
    """Minimal stand-in for the SDK serializer: camelCase attribute dict."""
    if isinstance(obj, list):
        return [_serialize(item) for item in obj]
    attribute_map = getattr(obj, "attribute_map", None)
    if attribute_map is None:
        return obj
    return {
        wire: _serialize(getattr(obj, attr))
        for attr, wire in attribute_map.items()
        if getattr(obj, attr) is not None
    }


def _effort(llm: ChatOCIGenAI, **kwargs: Any) -> Optional[str]:
    request = llm._prepare_request(
        [HumanMessage(content="hi")], stop=None, stream=False, **kwargs
    )
    return request.chat_request.reasoning_effort


# --------------- constructor field ---------------


@pytest.mark.parametrize(
    ("given", "sent"),
    [
        ("none", "NONE"),
        ("minimal", "MINIMAL"),
        ("low", "LOW"),
        ("Medium", "MEDIUM"),
        ("HIGH", "HIGH"),
    ],
)
def test_constructor_value_is_sent_upper_case(given: str, sent: str) -> None:
    assert _effort(_llm(reasoning_effort=given)) == sent


@pytest.mark.parametrize("model_id", [OPENAI, XAI, META])
def test_generic_api_models_forward_the_field(model_id: str) -> None:
    assert _effort(_llm(model_id, reasoning_effort="low")) == "LOW"


def test_unset_field_leaves_the_request_untouched() -> None:
    assert _effort(_llm()) is None


def test_field_wins_over_model_kwargs() -> None:
    llm = _llm(reasoning_effort="high", model_kwargs={"reasoning_effort": "low"})
    assert _effort(llm) == "HIGH"
    # The shared model_kwargs dict is not rewritten by the request build.
    assert llm.model_kwargs == {"reasoning_effort": "low"}


def test_model_kwargs_value_is_normalised_too() -> None:
    assert _effort(_llm(model_kwargs={"reasoning_effort": "low"})) == "LOW"


# --------------- call options ---------------


def test_bind_overrides_the_constructor_value() -> None:
    llm = _llm(reasoning_effort="low")
    assert _effort(llm, reasoning_effort="high") == "HIGH"
    # and the model object itself is unchanged for the next call
    assert _effort(llm) == "LOW"


def test_bind_none_switches_the_option_off() -> None:
    llm = _llm(reasoning_effort="low")
    assert _effort(llm, reasoning_effort=None) is None


def test_bound_runnable_reaches_the_client() -> None:
    llm = _llm()
    llm.client.chat.side_effect = RuntimeError("stop here")
    with pytest.raises(RuntimeError, match="stop here"):
        llm.bind(reasoning_effort="minimal").invoke("hi")
    request = llm.client.chat.call_args[0][0]
    assert request.chat_request.reasoning_effort == "MINIMAL"


# --------------- validation ---------------


@pytest.mark.parametrize("bad", ["xhigh", "", "lo w"])
def test_unknown_values_raise_one_clear_error(bad: str) -> None:
    with pytest.raises(ValueError, match="reasoning_effort must be one of") as info:
        _effort(_llm(reasoning_effort=bad))
    message = str(info.value)
    for option in ("'none'", "'minimal'", "'low'", "'medium'", "'high'"):
        assert option in message
    assert repr(bad) in message


@pytest.mark.parametrize("bad", [3, True, ["low"]])
def test_non_string_model_kwargs_values_raise_the_same_error(bad: Any) -> None:
    """The pydantic field only takes strings; model_kwargs is untyped."""
    with pytest.raises(ValueError, match="reasoning_effort must be one of"):
        _effort(_llm(model_kwargs={"reasoning_effort": bad}))


def test_invalid_value_is_rejected_before_the_client_is_called() -> None:
    llm = _llm(reasoning_effort="xhigh")
    with pytest.raises(ValueError, match="reasoning_effort"):
        llm.invoke("hi")
    llm.client.chat.assert_not_called()


def test_cohere_models_reject_reasoning_effort() -> None:
    with pytest.raises(ValueError, match="Cohere .* do not support .*reasoning_effort"):
        _effort(_llm(COHERE, reasoning_effort="low"))


def test_cohere_models_accept_an_explicit_none() -> None:
    llm = _llm(COHERE, model_kwargs={"reasoning_effort": None})
    request = llm._prepare_request(
        [HumanMessage(content="hi")], stop=None, stream=False
    )
    assert not hasattr(request.chat_request, "reasoning_effort")


# --------------- async wire dict ---------------


def test_async_request_carries_the_upper_case_value() -> None:
    llm = _llm(reasoning_effort="low")
    wire = llm._prepare_async_request([HumanMessage(content="hi")], None, False)
    assert wire["chat_request_dict"]["reasoningEffort"] == "LOW"


# --------------- Responses API transport ---------------


def _responses_payload(llm: ChatOCIGenAI, **kwargs: Any) -> Dict[str, Any]:
    request = llm._prepare_request(
        [HumanMessage(content="hi")], stop=None, stream=False, **kwargs
    )
    response = MagicMock()
    response.raise_for_status.return_value = None
    response.status_code = 200
    response.json.return_value = {"output": []}
    with (
        patch.object(llm, "_get_oci_signer", return_value=None),
        patch("requests.post", return_value=response) as post,
    ):
        llm._call_responses_api(request, stream=False)
    payload: Dict[str, Any] = post.call_args.kwargs["json"]
    return payload


def test_responses_api_nests_a_lower_case_effort() -> None:
    llm = _llm(reasoning_effort="Low", use_responses_api=True)
    payload = _responses_payload(llm)
    assert payload["reasoning"] == {"effort": "low"}
    assert "reasoning_effort" not in payload


def test_responses_api_call_option_overrides_the_field() -> None:
    llm = _llm(reasoning_effort="low", use_responses_api=True)
    assert _responses_payload(llm, reasoning_effort="high")["reasoning"] == {
        "effort": "high"
    }


def test_responses_api_without_effort_sends_no_reasoning_key() -> None:
    assert "reasoning" not in _responses_payload(_llm(use_responses_api=True))


def test_responses_api_rejects_unknown_values_too() -> None:
    with pytest.raises(ValueError, match="reasoning_effort must be one of"):
        _responses_payload(_llm(reasoning_effort="xhigh", use_responses_api=True))


# --------------- interplay with the function-tools retry ---------------


def test_explicit_none_keeps_tools_on_one_round_trip() -> None:
    """With reasoning already off, the #387 retry has nothing to change."""
    llm = _llm(reasoning_effort="none")
    seen: List[Optional[str]] = []

    def chat(request: Any) -> Any:
        seen.append(request.chat_request.reasoning_effort)
        raise RuntimeError("stop here")

    llm.client.chat.side_effect = chat
    with pytest.raises(RuntimeError, match="stop here"):
        llm.invoke("hi")
    assert seen == ["NONE"]
