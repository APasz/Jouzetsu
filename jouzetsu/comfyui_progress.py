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
from .backend_protocol import BackendError, ImageOperation, ImagePreview, ImageProgress, QueueJob
from .comfyui_workflow import Graph

log = logging.getLogger(__name__)
_PREVIEW_WITH_METADATA: Final = 4
_HEADER: Final = struct.Struct(">II")
_MAX_FRAME_BYTES: Final = 2 * 1024 * 1024
_MAX_METADATA_BYTES: Final = 16 * 1024
_MAX_PREVIEW_PIXELS: Final = 2048**2
_PREVIEW_INTERVAL: Final = 0.25
_CONNECT_SECONDS: Final = 2
_QUEUE_INTERVAL: Final = 3


def node_operation(node_type: str) -> ImageOperation:
    """Use known node classes, never user-supplied titles or inputs, for progress labels."""
    match node_type:
        case "KSampler" | "KSamplerAdvanced" | "SamplerCustom" | "SamplerCustomAdvanced":
            return ImageOperation.SAMPLING
        case "VAEDecode" | "VAEDecodeTiled":
            return ImageOperation.DECODING
        case "VAEEncode" | "VAEEncodeTiled" | "VAEEncodeForInpaint" | "CLIPTextEncode" | "CLIPTextEncodeSDXL":
            return ImageOperation.ENCODING
        case "ImageUpscaleWithModel" | "LatentUpscale" | "LatentUpscaleBy":
            return ImageOperation.UPSCALING
        case "ImageScale" | "ImageScaleBy" | "ImageScaleToTotalPixels":
            return ImageOperation.RESIZING
        case "SaveImage" | "PreviewImage":
            return ImageOperation.SAVING
        case "EmptyLatentImage" | "EmptySD3LatentImage" | "EmptyFlux2LatentImage" | "RepeatLatentBatch":
            return ImageOperation.PREPARING
        case "LoadImage" | "CheckpointLoaderSimple" | "CheckpointLoader" | "UpscaleModelLoader":
            return ImageOperation.LOADING
        case "UNETLoader" | "VAELoader" | "CLIPLoader" | "DualCLIPLoader" | "TripleCLIPLoader" | "LoraLoader":
            return ImageOperation.LOADING
        case _:
            return ImageOperation.PROCESSING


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

    def __init__(self, prompt_id: str, graph: Graph) -> None:
        self.prompt_id: str = prompt_id
        self.client_id: str | None = None
        self._latest: ImageProgress | None = None
        self._operations = {key: node_operation(node["class_type"]) for key, node in graph.items()}
        self._changed = asyncio.Event()
        self._queue_task: asyncio.Task[None] | None = None
        self._next_preview: float = 0
        self._node: str | None = None
        self._tracks_execution = False
        self._first_step: int = 0
        self._first_step_at: float = 0

    @property
    def latest(self) -> ImageProgress | None:
        return self._latest

    def _publish(self, progress: ImageProgress) -> None:
        if progress != self._latest:
            self._latest = progress
            self._changed.set()

    def _operation(self, node: str | None, display_node: object = None) -> ImageOperation:
        """Dynamically expanded nodes can refer back to a parent in the submitted graph."""
        if node in self._operations:
            return self._operations[node]
        if isinstance(display_node, str) and display_node in self._operations:
            return self._operations[display_node]
        return ImageOperation.PROCESSING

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
            if position != self._latest.position:
                self._publish(replace(self._latest, position=position))
            await asyncio.sleep(_QUEUE_INTERVAL)

    def update(self, event: dict[str, object], *, now: float) -> None:
        """Track this submission's executing node even when it never reports steps."""
        kind = event.get("type")
        if kind not in ("executing", "progress"):
            return
        data = json_object(event.get("data"))
        node = data.get("node")
        if data.get("prompt_id") != self.prompt_id or (node is not None and not isinstance(node, str)):
            return
        if kind == "executing":
            if "node" not in data or (self._tracks_execution and node == self._node):
                return
            operation = self._operation(node, data.get("display_node")) if node is not None else None
            preview = self._latest.preview if self._latest else None
            self._tracks_execution = True
            self._node = node
            self._publish(ImageProgress("running", operation=operation, preview=preview, stage_started_at=now))
            return

        # Once the server announces execution, late steps cannot switch or reopen the active node.
        if node is None:
            node = self._node
        if self._tracks_execution and (node is None or node != self._node):
            return
        step, total = data.get("value"), data.get("max")
        if type(step) is int and type(total) is int:
            self._step(node, step, total, now)

    def _step(self, node: str | None, step: int, total: int, now: float) -> None:
        """Estimate from distinct completed steps, excluding queue time and the first step's startup."""
        current = self._latest if self._node == node else None
        previous = current.steps if current else None
        if previous == (step, total):
            return
        if current and current.operation:
            operation = current.operation
            started_at = current.stage_started_at
        else:
            operation = self._operation(node)
            started_at = now
        if previous and (step < previous[0] or total != previous[1]):
            previous = None
            started_at = now

        baseline = previous is None or previous[0] == 0
        ends_at = None
        if not baseline and step < total and now > self._first_step_at:
            seconds_per_step = (now - self._first_step_at) / (step - self._first_step)
            ends_at = now + (total - step) * seconds_per_step
        progress = ImageProgress(
            "running",
            operation=operation,
            steps=(step, total),
            preview=self._latest.preview if self._latest else None,
            stage_started_at=started_at,
            estimated_end_at=ends_at,
        )
        if baseline:
            self._first_step = step
            self._first_step_at = now
        self._node = node
        self._publish(progress)

    async def _receive(self, socket: aiohttp.ClientWebSocketResponse) -> None:
        try:
            await self._read_frames(socket)
        finally:
            # Keep the last preview and observed step, but stop projecting after a disconnect.
            if self._latest and self._latest.estimated_end_at is not None:
                self._publish(replace(self._latest, estimated_end_at=None))

    async def _read_frames(self, socket: aiohttp.ClientWebSocketResponse) -> None:
        async for message in socket:
            try:
                if message.type == aiohttp.WSMsgType.TEXT:
                    self.update(json_object(json.loads(cast(str, message.data))), now=time.monotonic())
                elif message.type == aiohttp.WSMsgType.BINARY and time.monotonic() >= self._next_preview:
                    preview = await run_in_worker(_preview, cast(bytes, message.data), self.prompt_id)
                    if preview:
                        self._next_preview = time.monotonic() + _PREVIEW_INTERVAL
                        if self._latest and self._latest.stage == "running":
                            self._publish(replace(self._latest, preview=preview))
                        else:
                            self._publish(ImageProgress("running", preview=preview))
            except (
                BackendError,
                OSError,
                ValueError,
                OverflowError,
                RecursionError,
                SyntaxError,
                Image.DecompressionBombError,
            ):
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
                    flags = {"supports_preview_metadata": True, "jouzetsu_batch_preview": True}
                    await socket.send_json({"type": "feature_flags", "data": flags})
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
