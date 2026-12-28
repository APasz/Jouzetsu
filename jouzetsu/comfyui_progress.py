"""Best-effort progress for one ComfyUI job. HTTP remains authoritative."""

from __future__ import annotations

import asyncio
import json
import logging
import struct
import time
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import replace
from io import BytesIO
from typing import Final, cast
from uuid import uuid4

import aiohttp
from PIL import Image

from .async_workers import run_in_worker
from .backend_http import HttpTransport, json_object
from .backend_protocol import BackendError, ImagePreview, ImageProgress, QueueJob

log = logging.getLogger(__name__)
_PREVIEW_WITH_METADATA: Final = 4
_HEADER: Final = struct.Struct(">II")
_MAX_FRAME_BYTES: Final = 2 * 1024 * 1024
_MAX_METADATA_BYTES: Final = 16 * 1024
_MAX_PREVIEW_PIXELS: Final = 2048**2
_PREVIEW_INTERVAL: Final = 0.25
_CONNECT_SECONDS: Final = 2
_QUEUE_INTERVAL: Final = 3


def _preview(frame: bytes, prompt_id: str) -> ImagePreview | None:
    """Accept only tagged previews for this submission, never broadcast frames."""
    if len(frame) <= _HEADER.size:
        return None
    event, size = _HEADER.unpack_from(frame)
    offset = _HEADER.size + size
    if event != _PREVIEW_WITH_METADATA or size > _MAX_METADATA_BYTES or offset >= len(frame):
        return None
    metadata = json_object(json.loads(frame[_HEADER.size : offset]))
    media_type = metadata.get("image_type")
    if metadata.get("prompt_id") != prompt_id or media_type not in ("image/jpeg", "image/png"):
        return None
    data = frame[offset:]
    with Image.open(BytesIO(data), formats=("JPEG", "PNG")) as image:
        if (
            image.width * image.height > _MAX_PREVIEW_PIXELS
            or image.format != media_type.removeprefix("image/").upper()
            or getattr(image, "is_animated", False)
        ):
            return None
        # JPEG verify() only checks headers and admits truncated frames.
        _ = image.load()
    return ImagePreview(media_type, data)


class ComfyProgress:
    """Coalesce socket events and queue reads into the most recent snapshot."""

    def __init__(self, prompt_id: str) -> None:
        self.prompt_id: str = prompt_id
        self.client_id: str | None = None
        self._latest: ImageProgress | None = None
        self._changed = asyncio.Event()
        self._queue_task: asyncio.Task[None] | None = None
        self._next_preview: float = 0

    def _publish(self, progress: ImageProgress) -> None:
        if progress != self._latest:
            self._latest = progress
            self._changed.set()

    def poll(self, *, pending: bool, queue: Callable[[], Awaitable[tuple[QueueJob, ...]]]) -> None:
        """Keep optional queue reads off the critical path of per-job status checks."""
        if self._latest and self._latest.stage == "running":
            return
        if not pending:
            self._publish(ImageProgress("running"))
            return
        if not self._latest:
            self._publish(ImageProgress("pending"))
        elif self._queue_task is None:
            self._queue_task = asyncio.create_task(self._watch_position(queue))

    async def _watch_position(self, queue: Callable[[], Awaitable[tuple[QueueJob, ...]]]) -> None:
        while self._latest and self._latest.stage == "pending":
            try:
                jobs = await queue()
            except BackendError:
                jobs = ()
            if self._latest.stage != "pending":
                return
            position = next((i for i, job in enumerate(jobs, 1) if job.id == self.prompt_id), None)
            self._publish(ImageProgress("pending", position=position))
            await asyncio.sleep(_QUEUE_INTERVAL)

    async def _receive(self, socket: aiohttp.ClientWebSocketResponse) -> None:
        async for message in socket:
            try:
                if message.type == aiohttp.WSMsgType.TEXT:
                    event = json_object(json.loads(cast(str, message.data)))
                    if event.get("type") != "progress":
                        continue
                    data = json_object(event.get("data"))
                    value, total = data.get("value"), data.get("max")
                    if data.get("prompt_id") != self.prompt_id or type(value) is not int or type(total) is not int:
                        continue
                    self._publish(
                        ImageProgress(
                            "running",
                            sampling=(value, total),
                            preview=self._latest.preview if self._latest else None,
                        )
                    )
                elif message.type == aiohttp.WSMsgType.BINARY and time.monotonic() >= self._next_preview:
                    preview = await run_in_worker(_preview, cast(bytes, message.data), self.prompt_id)
                    if preview:
                        self._next_preview = time.monotonic() + _PREVIEW_INTERVAL
                        self._publish(
                            replace(
                                self._latest or ImageProgress("running"),
                                stage="running",
                                position=None,
                                preview=preview,
                            )
                        )
            except BackendError, OSError, ValueError, RecursionError, SyntaxError, Image.DecompressionBombError:
                log.debug("Ignored invalid ComfyUI progress frame")

    @asynccontextmanager
    async def listen(self, transport: HttpTransport) -> AsyncGenerator[None]:
        """Negotiate preview metadata before submitting. Older servers can still run jobs."""
        session = await transport.session()
        client_id = uuid4().hex
        socket: aiohttp.ClientWebSocketResponse | None = None
        reader: asyncio.Task[None] | None = None
        try:
            try:
                async with asyncio.timeout(_CONNECT_SECONDS):
                    socket = await session.ws_connect(
                        f"{transport.base_url}/ws",
                        params={"clientId": client_id},
                        max_msg_size=_MAX_FRAME_BYTES,
                    )
                    await socket.send_json({"type": "feature_flags", "data": {"supports_preview_metadata": True}})
                    self.client_id = client_id
                    reader = asyncio.create_task(self._receive(socket))
            except aiohttp.ClientError, TimeoutError, OSError:
                log.debug("ComfyUI progress socket unavailable, using job status")
            yield
        finally:
            tasks = [task for task in (reader, self._queue_task) if task is not None]
            for task in tasks:
                _ = task.cancel()
            for result in await asyncio.gather(*tasks, return_exceptions=True):
                if isinstance(result, Exception):
                    log.warning("ComfyUI progress unavailable error_type=%s", type(result).__name__)
            if socket is not None:
                try:
                    async with asyncio.timeout(1):
                        _ = await socket.close()
                except TimeoutError, aiohttp.ClientError, OSError:
                    log.debug("Could not confirm progress socket closure")

    async def events[T](self, operation: asyncio.Task[T]) -> AsyncGenerator[ImageProgress]:
        """Wake for either a new snapshot or completion without buffering stale frames."""
        operation.add_done_callback(lambda _: self._changed.set())
        try:
            while not operation.done():
                await self._changed.wait()
                self._changed.clear()
                if self._latest and not operation.done():
                    yield self._latest
        except asyncio.CancelledError, GeneratorExit:
            # The operation may already have failed while the consumer held the last event.
            _ = operation.cancel()
            _ = await asyncio.gather(operation, return_exceptions=True)
            raise
