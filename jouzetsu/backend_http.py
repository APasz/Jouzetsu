"""Protocol-neutral HTTP sessions, JSON boundaries and stream framing."""

from __future__ import annotations

import json
import os
import re
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator
from typing import Final, Literal, cast

import aiohttp

from .backend_protocol import BackendError, BackendErrorCategory

CONNECT_TIMEOUT: Final[float] = 10.0
DISCOVERY_TIMEOUT: Final[float] = 15.0
LOAD_TIMEOUT: Final[float] = 600.0
UNLOAD_TIMEOUT: Final[float] = 60.0
STREAM_IDLE_TIMEOUT: Final[float] = 120.0
_MAX_EVENT_BYTES: Final[int] = 1024 * 1024
_LINE_END = re.compile(rb"[\r\n]")


class HttpStatusError(BackendError):
    """Expose the status to adapters without retaining the response body."""

    def __init__(self, category: BackendErrorCategory, status: int) -> None:
        self.status: int = status
        super().__init__(category, f"The backend returned HTTP {status}.")


def protocol_error(
    message: str = "The backend returned an invalid streaming response.",
) -> BackendError:
    return BackendError(BackendErrorCategory.PROTOCOL, message)


def json_object(raw: object, *, error: str = "The backend returned an invalid JSON object.") -> dict[str, object]:
    if not isinstance(raw, dict) or any(not isinstance(key, str) for key in cast(dict[object, object], raw)):
        raise protocol_error(error)
    return cast(dict[str, object], raw)


async def iter_stream_data(chunks: AsyncIterable[bytes], *, framing: Literal["sse", "ndjson"]) -> AsyncIterator[bytes]:
    """Frame SSE events or NDJSON lines with the same per-event byte limit."""
    buffer = bytearray()
    lines: list[bytes] = []
    event_size = 0
    first_line = True
    skip_lf = False
    scan_from = 0
    async for chunk in chunks:
        if not chunk:
            continue
        if skip_lf:
            chunk = chunk.removeprefix(b"\n")
            skip_lf = False
        buffer.extend(chunk)
        line_start = 0
        while match := _LINE_END.search(buffer, scan_from):
            offset = match.start()
            line = bytes(buffer[line_start:offset])
            delimiter = buffer[offset]
            line_start = offset + 1
            if delimiter == 13:
                if line_start < len(buffer):
                    if buffer[line_start] == 10:
                        line_start += 1
                else:
                    skip_lf = True
            scan_from = line_start
            if first_line:
                line = line.removeprefix(b"\xef\xbb\xbf")
                first_line = False
            event_size += len(line) + 1
            if event_size > _MAX_EVENT_BYTES:
                raise protocol_error("A backend streaming event exceeded the size limit.")
            if framing == "ndjson":
                yield line
                event_size = 0
            elif not line:
                if lines:
                    yield b"\n".join(lines)
                lines.clear()
                event_size = 0
            else:
                field, _, value = line.partition(b":")
                if field == b"data":
                    lines.append(value.removeprefix(b" "))
        if line_start:
            del buffer[:line_start]
        scan_from = len(buffer)
        if len(buffer) + event_size > _MAX_EVENT_BYTES:
            raise protocol_error("A backend streaming event exceeded the size limit.")
    if framing == "ndjson" and buffer:
        yield bytes(buffer)
    elif buffer or lines:
        raise protocol_error("The backend disconnected during a streaming event.")


async def iter_sse_data(chunks: AsyncIterable[bytes]) -> AsyncIterator[str]:
    """Frame bounded SSE events across UTF-8, CR, LF and CRLF boundaries."""
    async for data in iter_stream_data(chunks, framing="sse"):
        try:
            yield data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise protocol_error() from exc


def nonnegative_integer(payload: dict[str, object], name: str) -> int | None:
    value = payload.get(name)
    if value is None:
        return None
    if type(value) is not int or value < 0:
        raise protocol_error("The backend returned an invalid count.")
    return value


def token_count(usage: dict[str, object], name: str) -> int | None:
    return nonnegative_integer(usage, name)


def encode_payload(payload: dict[str, object]) -> bytes:
    """Encode a prepared request without leaking request content in errors."""
    try:
        return json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise BackendError(
            BackendErrorCategory.INCOMPATIBLE,
            "The prepared request could not be encoded.",
        ) from exc


class HttpTransport:
    """One owned HTTP session per configured backend."""

    def __init__(self, base_url: str, *, api_key_env: str | None = None) -> None:
        self.base_url: str = base_url.rstrip("/")
        self._api_key_env = api_key_env
        self._session: aiohttp.ClientSession | None = None
        self._closed: bool = False

    async def session(self) -> aiohttp.ClientSession:
        if self._closed:
            raise RuntimeError("backend transport is closed")
        if self._session is None:
            headers: dict[str, str] = {}
            if self._api_key_env is not None:
                key = os.environ.get(self._api_key_env)
                if (
                    not key
                    or not key.isascii()
                    or any(character.isspace() or ord(character) < 32 or ord(character) == 127 for character in key)
                ):
                    raise BackendError(
                        BackendErrorCategory.INCOMPATIBLE,
                        "The configured API key environment variable is missing, empty, or invalid.",
                    )
                headers["Authorization"] = f"Bearer {key}"
            self._session = aiohttp.ClientSession(headers=headers)
        return self._session

    async def json_request(
        self,
        method: str,
        url: str,
        *,
        payload: dict[str, object] | None = None,
        timeout: float = DISCOVERY_TIMEOUT,
        unsupported: frozenset[int] = frozenset(),
        failure: BackendErrorCategory = BackendErrorCategory.PROTOCOL,
        expect_json: bool = True,
    ) -> dict[str, object] | None:
        try:
            session = await self.session()
            async with session.request(
                method,
                url,
                json=payload,
                timeout=aiohttp.ClientTimeout(total=timeout, sock_connect=CONNECT_TIMEOUT),
                allow_redirects=False,
            ) as response:
                if response.status in unsupported:
                    return None
                if response.status != 200:
                    raise HttpStatusError(failure, response.status)
                if not expect_json:
                    return None
                return json_object(cast(object, await response.json(content_type=None)))
        except TimeoutError as exc:
            raise BackendError(BackendErrorCategory.TIMEOUT, "The backend request timed out.") from exc
        except aiohttp.ClientConnectionError as exc:
            raise BackendError(BackendErrorCategory.OFFLINE, "The backend is unreachable.") from exc
        except (aiohttp.ClientError, ValueError, TypeError, RecursionError) as exc:
            raise protocol_error("The backend returned an invalid JSON response.") from exc

    async def stream_json_request(
        self, url: str, *, payload: dict[str, object], failure: BackendErrorCategory
    ) -> AsyncGenerator[dict[str, object]]:
        """Read bounded NDJSON events without imposing a total transfer duration."""
        try:
            session = await self.session()
            async with session.post(
                url,
                json=payload,
                timeout=aiohttp.ClientTimeout(total=None, sock_connect=CONNECT_TIMEOUT, sock_read=STREAM_IDLE_TIMEOUT),
                allow_redirects=False,
            ) as response:
                if response.status != 200:
                    raise HttpStatusError(failure, response.status)
                async for data in iter_stream_data(response.content.iter_any(), framing="ndjson"):
                    if data.strip():
                        yield json_object(json.loads(data))
        except TimeoutError as exc:
            raise BackendError(
                BackendErrorCategory.TIMEOUT, "The backend stopped reporting download progress."
            ) from exc
        except aiohttp.ClientConnectionError as exc:
            raise BackendError(BackendErrorCategory.OFFLINE, "The backend connection was lost.") from exc
        except (aiohttp.ClientError, ValueError, TypeError) as exc:
            raise protocol_error("The backend returned invalid download progress.") from exc

    async def close(self) -> None:
        self._closed = True
        if self._session is not None:
            await self._session.close()
