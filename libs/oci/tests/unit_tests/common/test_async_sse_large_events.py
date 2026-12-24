# Copyright (c) 2026 Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0 as shown at https://oss.oracle.com/licenses/upl/

"""Large Server-Sent Events on the aiohttp fallback transport (#398).

aiohttp's line iterator raises ``LineTooLong`` for any line longer than twice
its read buffer (512 KiB by default) and puts the payload in the message. A
large JSON event is one ``data:`` line, so the parser reads bounded chunks and
splits lines itself, with its own documented cap.
"""

import json
from typing import Any, AsyncIterator, Dict, List
from unittest.mock import MagicMock, Mock

import pytest
from aiohttp import StreamReader

from langchain_oci.common.async_support import OCIAsyncClient, OCIAsyncSSEEventTooLarge

AIOHTTP_DEFAULT_LIMIT = 256 * 1024
AIOHTTP_LINE_CAP = 2 * AIOHTTP_DEFAULT_LIMIT  # LineTooLong above this


def _client(**attrs: int) -> OCIAsyncClient:
    client = OCIAsyncClient(
        service_endpoint="https://test.endpoint.com", signer=MagicMock()
    )
    for name, value in attrs.items():
        setattr(client, name, value)
    return client


def _reader(payload: bytes) -> StreamReader:
    reader = StreamReader(Mock(_reading_paused=False), limit=AIOHTTP_DEFAULT_LIMIT)
    reader.feed_data(payload)
    reader.feed_eof()
    return reader


def _data_line(total_bytes: int) -> bytes:
    """One ``data:`` line of exactly *total_bytes* including its newline."""
    prefix, suffix = b'data: {"text":"', b'"}\n'
    return prefix + b"x" * (total_bytes - len(prefix) - len(suffix)) + suffix


async def _events(client: OCIAsyncClient, content: Any) -> List[Dict[str, Any]]:
    return [event async for event in client._parse_sse_async(content)]


class _ChunkedBody:
    """Stand-in for ``aiohttp.StreamReader`` that yields preset network reads."""

    def __init__(self, chunks: List[bytes]) -> None:
        self.chunks = chunks
        self.requested_sizes: List[int] = []

    async def iter_chunked(self, n: int) -> AsyncIterator[bytes]:
        self.requested_sizes.append(n)
        for chunk in self.chunks:
            yield chunk


# --------------- the reported boundary ---------------


@pytest.mark.parametrize(
    "size", [AIOHTTP_LINE_CAP, AIOHTTP_LINE_CAP + 1, 2 * 1024 * 1024]
)
async def test_one_large_data_line_is_one_event(size: int) -> None:
    events = await _events(_client(), _reader(_data_line(size)))
    assert len(events) == 1
    assert len(events[0]["text"]) == size - len(b'data: {"text":""}\n')


async def test_many_medium_lines_in_one_stream() -> None:
    payload = b"".join(_data_line(64 * 1024) for _ in range(10))
    events = await _events(_client(), _reader(payload))
    assert len(events) == 10


async def test_large_line_between_small_events() -> None:
    payload = (
        b'data: {"n": 1}\n\n' + _data_line(AIOHTTP_LINE_CAP + 7) + b'\ndata: {"n": 3}\n'
    )
    events = await _events(_client(), _reader(payload))
    assert [e.get("n") for e in events] == [1, None, 3]


# --------------- lines split across network reads ---------------


async def test_line_split_across_reads_is_reassembled() -> None:
    line = b'data: {"message": "split across reads"}\n'
    body = _ChunkedBody([line[:7], line[7:20], line[20:]])
    events = await _events(_client(), body)
    assert events == [{"message": "split across reads"}]


async def test_read_boundary_inside_a_multibyte_character() -> None:
    text = "héllo wörld ✓"
    line = (
        b"data: " + json.dumps({"t": text}, ensure_ascii=False).encode("utf-8") + b"\n"
    )
    cut = line.index("ö".encode("utf-8")) + 1  # between the two bytes of ö
    events = await _events(_client(), _ChunkedBody([line[:cut], line[cut:]]))
    assert events == [{"t": text}]


async def test_several_events_in_one_read() -> None:
    body = _ChunkedBody(
        [b'data: {"a": 1}\n\ndata: {"a": 2}\nevent: ping\ndata: {"a": 3}\n']
    )
    assert await _events(_client(), body) == [{"a": 1}, {"a": 2}, {"a": 3}]


async def test_crlf_lines_and_missing_final_newline() -> None:
    body = _ChunkedBody([b'data: {"a": 1}\r\n', b'data: {"a": 2}'])
    assert await _events(_client(), body) == [{"a": 1}, {"a": 2}]


async def test_reads_use_the_configured_chunk_size() -> None:
    body = _ChunkedBody([b'data: {"a": 1}\n'])
    await _events(_client(sse_read_chunk_bytes=1234), body)
    assert body.requested_sizes == [1234]


# --------------- the parser's own cap ---------------


async def test_event_over_the_cap_raises_without_payload() -> None:
    client = _client(max_sse_event_bytes=1000)
    secret = b"s3cr3t-" * 200  # 1400 bytes, never to appear in the error
    with pytest.raises(OCIAsyncSSEEventTooLarge) as info:
        await _events(client, _reader(b'data: {"k":"' + secret + b'"}\n'))
    message = str(info.value)
    assert "s3cr3t" not in message
    assert "1000-byte limit" in message
    assert "max_sse_event_bytes" in message
    assert info.value.limit == 1000
    assert info.value.size > 1000


async def test_cap_applies_per_line_not_per_stream() -> None:
    client = _client(max_sse_event_bytes=2048)
    payload = b"".join(_data_line(1024) for _ in range(50))
    assert len(await _events(client, _reader(payload))) == 50


async def test_cap_is_checked_while_the_line_is_still_arriving() -> None:
    """The error fires once the partial line is over the cap, before EOF."""
    client = _client(max_sse_event_bytes=100)

    class _NeverEnding:
        async def iter_chunked(self, n: int) -> AsyncIterator[bytes]:
            while True:
                yield b"x" * 64

    with pytest.raises(OCIAsyncSSEEventTooLarge):
        await _events(client, _NeverEnding())


async def test_default_cap_is_documented_at_16_mib() -> None:
    assert OCIAsyncClient.max_sse_event_bytes == 16 * 1024 * 1024
    assert OCIAsyncClient.sse_read_chunk_bytes == 64 * 1024
