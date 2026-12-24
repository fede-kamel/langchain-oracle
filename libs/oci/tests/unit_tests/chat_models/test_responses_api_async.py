# Copyright (c) 2026 Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0 as shown at https://oss.oracle.com/licenses/upl/

"""``use_responses_api=True`` must select the Responses API on async paths too.

``ainvoke`` / ``astream`` used to build a Chat API request and send it through
the async client regardless of the flag (#397). They now run the synchronous
``/v1/responses`` path in a worker thread, so both transports see the same
payload, parsing and errors.
"""

from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import AIMessage, AIMessageChunk

from langchain_oci.chat_models import ChatOCIGenAI
from langchain_oci.common import async_support

MODEL = "xai.grok-4.20-multi-agent-0309"
RESPONSES_URL_SUFFIX = "/v1/responses"


def _llm(**kwargs: Any) -> ChatOCIGenAI:
    return ChatOCIGenAI(model_id=MODEL, client=MagicMock(), **kwargs)


def _json_response(text: str = "OK") -> MagicMock:
    res = MagicMock()
    res.raise_for_status = lambda: None
    res.json.return_value = {
        "model": MODEL,
        "output": [
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text}],
            }
        ],
        "usage": {"input_tokens": 5, "output_tokens": 1},
    }
    res.headers = {"opc-request-id": "req-1", "content-length": "42"}
    return res


def _sse_response(deltas: List[str]) -> MagicMock:
    lines: List[str] = ['data: {"type":"response.created"}', ""]
    for delta in deltas:
        lines.append(f'data: {{"type":"response.output_text.delta","delta":"{delta}"}}')
        lines.append("")
    lines += [
        'data: {"type":"response.completed","response":{"id":"resp-1",'
        '"status":"completed","usage":{"input_tokens":5,"output_tokens":3}}}',
        "",
    ]
    res = MagicMock()
    res.raise_for_status = lambda: None
    res.iter_lines.return_value = iter(lines)
    return res


@pytest.fixture()
def chat_api_blocked(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Fail loudly if anything reaches the async Chat API client."""
    guard = MagicMock(side_effect=AssertionError("Chat API async client was used"))
    monkeypatch.setattr(async_support.OCIAsyncClient, "chat_async", guard)
    return guard


class _TokenCollector(AsyncCallbackHandler):
    def __init__(self) -> None:
        self.tokens: List[str] = []

    async def on_llm_new_token(self, token: Any, *args: Any, **kwargs: Any) -> None:
        self.tokens.append(str(token))


# --------------- ainvoke ---------------


async def test_ainvoke_uses_the_responses_api(chat_api_blocked: MagicMock) -> None:
    llm = _llm(use_responses_api=True)
    with (
        patch.object(llm, "_get_oci_signer", return_value=None),
        patch("requests.post", return_value=_json_response("OK")) as post,
    ):
        result = await llm.ainvoke("Reply with exactly: OK")

    assert isinstance(result, AIMessage)
    assert result.content == "OK"
    post.assert_called_once()
    assert post.call_args.args[0].endswith(RESPONSES_URL_SUFFIX)
    assert post.call_args.kwargs["stream"] is False
    chat_api_blocked.assert_not_called()


async def test_ainvoke_with_is_stream_uses_the_responses_api(
    chat_api_blocked: MagicMock,
) -> None:
    """``is_stream=True`` makes ``_agenerate`` delegate to streaming; that must
    not fall back to the Chat API either."""
    llm = _llm(use_responses_api=True, is_stream=True)
    with (
        patch.object(llm, "_get_oci_signer", return_value=None),
        patch("requests.post", return_value=_sse_response(["1 ", "2 ", "3"])) as post,
    ):
        result = await llm.ainvoke("Count: 1 2 3")

    assert result.content == "1 2 3"
    post.assert_called_once()
    assert post.call_args.kwargs["stream"] is True
    chat_api_blocked.assert_not_called()


async def test_ainvoke_payload_matches_invoke(chat_api_blocked: MagicMock) -> None:
    llm = _llm(use_responses_api=True, temperature=0.2, max_tokens=50)
    payloads: Dict[str, Any] = {}
    with (
        patch.object(llm, "_get_oci_signer", return_value=None),
        patch("requests.post", side_effect=lambda *a, **k: _json_response()) as post,
    ):
        llm.invoke("hi")
        payloads["sync"] = post.call_args.kwargs["json"]
        await llm.ainvoke("hi")
        payloads["async"] = post.call_args.kwargs["json"]

    assert payloads["sync"] == payloads["async"]
    assert payloads["async"]["max_output_tokens"] == 50
    assert payloads["async"]["temperature"] == 0.2


# --------------- astream ---------------


async def test_astream_uses_the_responses_api(chat_api_blocked: MagicMock) -> None:
    llm = _llm(use_responses_api=True)
    collector = _TokenCollector()
    with (
        patch.object(llm, "_get_oci_signer", return_value=None),
        patch("requests.post", return_value=_sse_response(["1 ", "2 ", "3"])) as post,
    ):
        stream = llm.astream("Count: 1 2 3", config={"callbacks": [collector]})
        chunks = [chunk async for chunk in stream]

    assert all(isinstance(chunk, AIMessageChunk) for chunk in chunks)
    assert "".join(str(chunk.content) for chunk in chunks) == "1 2 3"
    # langchain-core fires on_llm_new_token for every chunk, including the
    # empty completion chunk, exactly as it does for the sync stream().
    assert [token for token in collector.tokens if token] == ["1 ", "2 ", "3"]
    post.assert_called_once()
    assert post.call_args.args[0].endswith(RESPONSES_URL_SUFFIX)
    assert post.call_args.kwargs["stream"] is True
    chat_api_blocked.assert_not_called()


async def test_astream_surfaces_the_completed_event(
    chat_api_blocked: MagicMock,
) -> None:
    llm = _llm(use_responses_api=True)
    with (
        patch.object(llm, "_get_oci_signer", return_value=None),
        patch("requests.post", return_value=_sse_response(["x"])),
    ):
        chunks = [chunk async for chunk in llm.astream("hi")]

    completed = [c for c in chunks if "status" in c.additional_kwargs]
    assert len(completed) == 1
    assert completed[0].content == ""
    assert completed[0].additional_kwargs["status"] == "completed"
    assert completed[0].additional_kwargs["usage"] == {
        "input_tokens": 5,
        "output_tokens": 3,
    }


# --------------- errors and the other transport ---------------


async def test_async_responses_errors_propagate(chat_api_blocked: MagicMock) -> None:
    import requests

    llm = _llm(use_responses_api=True)
    failing = MagicMock()
    failing.raise_for_status.side_effect = requests.HTTPError("503 Service Unavailable")
    with (
        patch.object(llm, "_get_oci_signer", return_value=None),
        patch("requests.post", return_value=failing),
    ):
        with pytest.raises(requests.HTTPError, match="503"):
            await llm.ainvoke("hi")


async def test_chat_api_async_paths_are_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the flag off, async calls still go through the async Chat API client."""
    reached = MagicMock(side_effect=RuntimeError("reached chat_async"))
    monkeypatch.setattr(async_support.OCIAsyncClient, "chat_async", reached)
    llm = _llm(use_responses_api=False, service_endpoint="https://example.invalid")
    with patch("requests.post", side_effect=AssertionError("Responses API was used")):
        with pytest.raises(RuntimeError, match="reached chat_async"):
            await llm.ainvoke("hi")
        with pytest.raises(RuntimeError, match="reached chat_async"):
            async for _ in llm.astream("hi"):
                pass
    assert reached.call_count == 2
