"""ComfyUI API workflows for explicit text-to-image requests."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import secrets
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Final, Literal, TypedDict, cast, override
from uuid import uuid4

import aiohttp

from .async_workers import complete_before_cancelling, run_in_worker
from .backend_base import BackendBase
from .backend_http import (
    CONNECT_TIMEOUT,
    STREAM_IDLE_TIMEOUT,
    HttpTransport,
    json_object,
    nonnegative_integer,
    protocol_error,
)
from .backend_models import BackendConfig, validate_model_id
from .backend_protocol import (
    BackendError,
    BackendErrorCategory,
    GenerationRequest,
    ImageResult,
    ModelDiscovery,
)
from .image_storage import ImageLimits, ImageStorage
from .models import ImageAttachment
from .runtime import ModelDescriptor

log = logging.getLogger(__name__)
_POLL_SECONDS: Final = 0.75
_JOB_TIMEOUT_SECONDS: Final = 1800
_CANCEL_TIMEOUT_SECONDS: Final = 5
_DOWNLOAD_CHUNK_BYTES: Final = 64 * 1024
_SEED_BITS: Final = 53  # Keep seeds exactly representable in the ComfyUI browser editor.
_PROMPT: Final = "{{prompt}}"
_SEED: Final = "{{seed}}"


class _Node(TypedDict):
    class_type: str
    inputs: dict[str, object]


type _Graph = dict[str, _Node]


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate workflow key")
    return fields


def _finite_float(token: str) -> float:
    number = float(token)
    if not math.isfinite(number):
        raise ValueError("non-finite workflow number")
    return number


@dataclass(frozen=True, slots=True)
class Workflow:
    """A trusted API graph. User input can only change designated input values."""

    graph: _Graph
    bindings: dict[str, tuple[str, ...]]

    @classmethod
    def load(cls, path: Path) -> Workflow:
        try:
            validate_model_id(path.stem)
            graph = json_object(
                json.loads(
                    path.read_bytes(),
                    object_pairs_hook=_unique_object,
                    parse_float=_finite_float,
                    parse_constant=_finite_float,
                )
            )
            bindings: dict[str, tuple[str, ...]] = {}
            has_prompt = False
            for node_id, raw in graph.items():
                node = json_object(raw)
                node_class = node.get("class_type")
                if not node_id.strip() or not isinstance(node_class, str) or not node_class.strip():
                    raise ValueError("missing node class")
                inputs = json_object(node.get("inputs"))
                names = tuple(name for name, value in inputs.items() if value in (_PROMPT, _SEED))
                if names:
                    bindings[node_id] = names
                    has_prompt = has_prompt or _PROMPT in inputs.values()
            if not has_prompt:
                raise ValueError("missing prompt binding")
            return cls(cast(_Graph, graph), bindings)
        except (OSError, ValueError, BackendError, RecursionError) as exc:
            raise BackendError(
                BackendErrorCategory.INCOMPATIBLE,
                f"Invalid workflow {path.name}. Use ComfyUI API JSON with {_PROMPT} as a node input.",
            ) from exc

    def bind(self, prompt: str) -> _Graph:
        """Copy only the nodes with per-request values. Keep fixed seeds intact."""
        graph = self.graph.copy()
        seed = secrets.randbits(_SEED_BITS)
        for node_id, names in self.bindings.items():
            node = graph[node_id].copy()
            inputs = node["inputs"].copy()
            for name in names:
                inputs[name] = prompt if inputs[name] == _PROMPT else seed
            node["inputs"] = inputs
            graph[node_id] = node
        return graph


def _load_workflows(directory: Path) -> tuple[dict[str, Workflow], tuple[str, ...]]:
    """Isolate invalid files without keeping stale graphs executable."""
    try:
        paths = sorted(directory.iterdir())
    except FileNotFoundError:
        return {}, ()
    except OSError as exc:
        raise BackendError(BackendErrorCategory.INCOMPATIBLE, "Cannot read the ComfyUI workflow directory.") from exc
    workflows: dict[str, Workflow] = {}
    warnings: list[str] = []
    for path in paths:
        if path.suffix != ".json" or not path.is_file():
            continue
        try:
            workflows[path.stem] = Workflow.load(path)
        except BackendError as exc:
            warnings.append(str(exc))
    return workflows, tuple(warnings)


@dataclass(frozen=True, slots=True)
class _Output:
    filename: str
    subfolder: str
    kind: Literal["temp", "output"]

    @classmethod
    def parse(cls, raw: object) -> _Output:
        item = json_object(raw)
        filename, folder, kind = item.get("filename"), item.get("subfolder", ""), item.get("type")
        if (
            not isinstance(filename, str)
            or not filename
            or not isinstance(folder, str)
            or kind not in ("temp", "output")
        ):
            raise protocol_error("ComfyUI returned an invalid image reference.")
        return cls(filename, folder, kind)


def _outputs(raw: dict[str, object], limits: ImageLimits) -> list[_Output]:
    outputs: list[_Output] = []
    for node in raw.values():
        images = json_object(node).get("images", [])
        if not isinstance(images, list):
            raise protocol_error("ComfyUI returned an invalid image list.")
        items = cast(list[object], images)
        limits.validate_image_count(len(outputs) + len(items))
        outputs.extend(_Output.parse(item) for item in items)
    if not outputs:
        raise protocol_error("ComfyUI finished without any output images.")
    return outputs


class ComfyUIBackend(BackendBase[HttpTransport]):
    """Run named local workflows through the prompt and per-job APIs."""

    def __init__(self, config: BackendConfig, *, images: ImageStorage | None, workflows: Path | None) -> None:
        super().__init__(config.id, HttpTransport(config.base_url, api_key_env=config.api_key_env))
        self._images = images
        self._directory = workflows
        self._workflows: dict[str, Workflow] = {}

    @property
    def model_management(self) -> None:
        return None

    async def free_memory(self) -> None:
        base = self._transport.base_url
        queue = await self._transport.json_request("GET", f"{base}/prompt")
        assert queue is not None
        remaining = nonnegative_integer(json_object(queue.get("exec_info")), "queue_remaining")
        if remaining is None:
            raise protocol_error("ComfyUI did not report its queue size.")
        if remaining:
            raise BackendError(BackendErrorCategory.OTHER, "ComfyUI has queued or active work. Try again when idle.")
        _ = await self._transport.json_request(
            "POST", f"{base}/free", payload={"free_memory": True, "unload_models": True}, expect_json=False
        )

    @override
    async def discover_models(self) -> ModelDiscovery:
        stats = await self._transport.json_request("GET", f"{self._transport.base_url}/system_stats")
        if stats is None or not isinstance(stats.get("system"), dict):
            raise protocol_error("Expected a ComfyUI server at the configured URL.")
        version = json_object(stats["system"]).get("comfyui_version")
        if version is not None and not isinstance(version, str):
            raise protocol_error("ComfyUI reported an invalid server version.")
        workflows: dict[str, Workflow] = {}
        warnings: tuple[str, ...] = ()
        if self._directory is not None:
            workflows, warnings = await run_in_worker(_load_workflows, self._directory)
        try:
            models = tuple(ModelDescriptor(name, name) for name in workflows)
            discovery = ModelDiscovery(True, models, server_version=version, warnings=warnings)
        except ValueError as exc:
            raise protocol_error("Invalid ComfyUI inventory or version.") from exc
        self._workflows = workflows
        return discovery

    def stream(self, request: GenerationRequest) -> AsyncGenerator[ImageResult]:
        """Capture the current graph without starting or mutating the remote queue."""
        request.validate_backend(self.id)
        if self._images is None:
            raise RuntimeError("image storage is required to generate images")
        workflow = self._workflows.get(request.model.model_id)
        if workflow is None:
            raise BackendError(BackendErrorCategory.INCOMPATIBLE, "Refresh ComfyUI workflows before generating.")
        message = request.messages[0]
        if len(request.messages) != 1 or message.role != "user" or message.images or not message.content.strip():
            raise BackendError(BackendErrorCategory.INCOMPATIBLE, "ComfyUI requires one explicit text prompt.")
        return self._generate(workflow, message.content, self._images)

    async def _generate(self, workflow: Workflow, prompt: str, images: ImageStorage) -> AsyncGenerator[ImageResult]:
        limits = images.limits
        result = await self._execute(workflow.bind(prompt))
        try:
            outputs = _outputs(result, limits)
            attachments: list[ImageAttachment] = []
            remaining = limits.max_batch_bytes
            for output in outputs:
                limit = min(limits.max_image_bytes, remaining)
                attachment = await run_in_worker(images.store, await self._download(output, limit), output.filename)
                remaining -= attachment.size_bytes
                attachments.append(attachment)
        except ValueError as exc:
            raise protocol_error("ComfyUI returned an invalid image or exceeded the image limits.") from exc
        yield ImageResult(tuple(attachments))

    async def _execute(self, graph: _Graph) -> dict[str, object]:
        prompt_id = str(uuid4())
        base = self._transport.base_url
        job_url = f"{base}/api/jobs/{prompt_id}"
        try:
            async with asyncio.timeout(_JOB_TIMEOUT_SECONDS):
                receipt = await complete_before_cancelling(
                    self._transport.json_request(
                        "POST",
                        f"{base}/prompt",
                        payload={"prompt": graph, "prompt_id": prompt_id},
                        failure=BackendErrorCategory.INCOMPATIBLE,
                    )
                )
                if receipt is None or receipt.get("prompt_id") != prompt_id:
                    raise protocol_error("ComfyUI did not confirm the submitted job ID.")
                if json_object(receipt.get("node_errors", {})):
                    raise BackendError(
                        BackendErrorCategory.INCOMPATIBLE,
                        "ComfyUI rejected part of the workflow. Check the nodes and installed models.",
                    )
                while True:
                    job = await self._transport.json_request("GET", job_url)
                    if job is None or job.get("id") != prompt_id:
                        raise protocol_error("ComfyUI returned a different job.")
                    match job.get("status"):
                        case "pending" | "in_progress":
                            await asyncio.sleep(_POLL_SECONDS)
                        case "completed" | "failed" | "cancelled":
                            break
                        case _:
                            raise protocol_error("ComfyUI returned an unknown job status.")
        except (asyncio.CancelledError, TimeoutError, BackendError) as exc:
            # An interrupted submission may have reached the server. Never interrupt other clients.
            try:
                _ = await self._transport.json_request("POST", f"{job_url}/cancel", timeout=_CANCEL_TIMEOUT_SECONDS)
            except BackendError:
                log.warning("ComfyUI cancellation unconfirmed job_id=%s", prompt_id)
            if isinstance(exc, TimeoutError):
                raise BackendError(BackendErrorCategory.TIMEOUT, "ComfyUI generation timed out.") from exc
            raise
        if job["status"] != "completed":
            raise BackendError(
                BackendErrorCategory.OTHER, "ComfyUI did not complete the workflow. Check the server log."
            )
        return json_object(job.get("outputs"))

    async def _download(self, output: _Output, limit: int) -> bytes:
        if not limit:
            raise protocol_error("ComfyUI output exceeded the batch size limit.")
        session = await self._transport.session()
        params = {"filename": output.filename, "subfolder": output.subfolder, "type": output.kind}
        try:
            async with session.get(
                f"{self._transport.base_url}/view",
                params=params,
                allow_redirects=False,
                timeout=aiohttp.ClientTimeout(total=STREAM_IDLE_TIMEOUT, sock_connect=CONNECT_TIMEOUT),
            ) as response:
                if response.status != 200:
                    raise protocol_error(f"ComfyUI image retrieval returned HTTP {response.status}.")
                data = BytesIO()
                async for chunk in response.content.iter_chunked(_DOWNLOAD_CHUNK_BYTES):
                    if data.tell() + len(chunk) > limit:
                        raise protocol_error("ComfyUI output exceeded the image size limit.")
                    _ = data.write(chunk)
                return data.getvalue()
        except TimeoutError as exc:
            raise BackendError(BackendErrorCategory.TIMEOUT, "ComfyUI image retrieval timed out.") from exc
        except aiohttp.ClientError as exc:
            raise protocol_error("Could not retrieve the ComfyUI image.") from exc
