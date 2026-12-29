"""ComfyUI API workflows for explicit image generation and editing requests."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import time
from collections.abc import AsyncGenerator
from contextlib import aclosing
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Final, Literal, cast, override
from urllib.parse import urlsplit
from uuid import uuid4

import aiohttp

from .async_workers import complete_before_cancelling, run_in_worker
from .backend_base import BackendBase
from .backend_http import (
    CONNECT_TIMEOUT,
    STREAM_IDLE_TIMEOUT,
    HttpStatusError,
    HttpTransport,
    json_object,
    nonnegative_integer,
    protocol_error,
)
from .backend_models import BackendConfig
from .backend_protocol import (
    BackendError,
    BackendErrorCategory,
    GenerationRequest,
    ImageOperation,
    ImageProgress,
    ImageResult,
    ModelDiscovery,
    PreparedImage,
    QueueJob,
)
from .comfyui_progress import ComfyProgress, node_operation
from .comfyui_workflow import Graph, Workflow
from .image_generation import ImageGeneration, ImageSetting
from .image_storage import ImageLimits, ImageStorage
from .models import ImageAttachment, ImageCrop, ImageMediaType
from .runtime import ModelDescriptor

log = logging.getLogger(__name__)
_RUNNING: Final = "in_progress"
_QUEUE_STATUSES: Final = (_RUNNING, "pending")
_POLL_SECONDS: Final = 0.75
_STATUS_TIMEOUT_RETRIES: Final = 2
_QUEUE_TIMEOUT_SECONDS: Final = 5
_JOB_TIMEOUT_SECONDS: Final = 1800
_CANCEL_TIMEOUT_SECONDS: Final = 5
_DOWNLOAD_CHUNK_BYTES: Final = 64 * 1024
_INPUT_FOLDER: Final = "jouzetsu"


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


def _job_request_message(error: BackendError, *, accepted: bool) -> str | None:
    """Describe the last confirmed operation, preserving more specific adapter errors."""
    match error:
        case HttpStatusError(status=404) if accepted:
            return "ComfyUI cannot find the image job (HTTP 404). Check the job history."
        case HttpStatusError(status=status):
            reason = "could not report the job status" if accepted else "did not confirm the image job"
            return f"ComfyUI {reason} (HTTP {status}). Check the server log."
        case BackendError(category=BackendErrorCategory.TIMEOUT):
            reason = (
                "ComfyUI accepted the image job but stopped responding."
                if accepted
                else "ComfyUI did not confirm the image job in time."
            )
            return f"{reason} Check the queue before you try again."
        case BackendError(category=BackendErrorCategory.OFFLINE):
            return "Jouzetsu cannot reach ComfyUI. Check the connection. Refresh the workflows."
        case _:
            return None


def _workflow_failure(error: object) -> BackendError:
    """Translate known execution details without exposing inputs, paths or tracebacks."""
    match error:
        case {"exception_type": "torch.OutOfMemoryError" | "torch.cuda.OutOfMemoryError" | "MemoryError"}:
            message = "ComfyUI ran out of memory. Reduce the image size or batch size."
        case {"exception_type": "FileNotFoundError"}:
            message = "ComfyUI could not find a file. Check the models and input files."
        case {"node_type": str(node)} if node_operation(node) is ImageOperation.DECODING:
            message = "ComfyUI could not decode the image. Check the VAE model."
        case {"node_type": str(node)} if node_operation(node) is ImageOperation.SAMPLING:
            message = "Image sampling failed in ComfyUI. Check the server log."
        case _:
            message = "The ComfyUI workflow failed. Check the server log."
    return BackendError(BackendErrorCategory.OTHER, message)


class ComfyUIBackend(BackendBase[HttpTransport]):
    """Run named local workflows through the prompt and per-job APIs."""

    def __init__(self, config: BackendConfig, *, images: ImageStorage | None, workflows: Path | None) -> None:
        super().__init__(config.id, HttpTransport(config.base_url, api_key_env=config.api_key_env))
        base = self._transport.base_url
        self._api_url = base if urlsplit(base).path.endswith("/api") else f"{base}/api"
        self._images = images
        self._directory = workflows
        self._workflows: dict[str, Workflow] = {}
        self._submitted_workflows: dict[str, str] = {}

    @property
    def model_management(self) -> None:
        return None

    async def queue_jobs(self) -> tuple[QueueJob, ...]:
        """Request job summaries only. The raw /queue endpoint includes other clients' graphs."""
        url = f"{self._api_url}/jobs?status={','.join(_QUEUE_STATUSES)}"
        response = await self._transport.json_request("GET", url, timeout=_QUEUE_TIMEOUT_SECONDS)
        assert response is not None
        items = response.get("jobs")
        if not isinstance(items, list):
            raise protocol_error("ComfyUI returned an invalid queue.")
        jobs = [self._queue_job(item) for item in cast(list[object], items)]
        # The jobs API sorts by creation time, but ComfyUI schedules by priority then ID.
        jobs.sort(key=lambda job: (not job.running, job.priority, job.id))
        return tuple(jobs)

    def _queue_job(self, raw: object) -> QueueJob:
        item = json_object(raw, error="ComfyUI returned an invalid queue entry.")
        job_id, status, priority = item.get("id"), item.get("status"), item.get("priority")
        if (
            not isinstance(job_id, str)
            or not job_id
            or job_id != job_id.strip()
            or not job_id.isprintable()
            or status not in _QUEUE_STATUSES
            or not (type(priority) is int or (type(priority) is float and math.isfinite(priority)))
        ):
            raise protocol_error("ComfyUI returned an invalid queue entry.")
        try:
            created = nonnegative_integer(item, "create_time")
            submitted_at = created / 1000 if created is not None else None
        except (BackendError, OverflowError) as exc:
            raise protocol_error("ComfyUI returned an invalid submission time.") from exc
        return QueueJob(
            job_id,
            running=status == _RUNNING,
            priority=priority,
            submitted_at=submitted_at,
            workflow=self._submitted_workflows.get(job_id),
        )

    async def is_idle(self) -> bool:
        queue = await self._transport.json_request("GET", f"{self._api_url}/prompt", timeout=_QUEUE_TIMEOUT_SECONDS)
        assert queue is not None
        remaining = nonnegative_integer(json_object(queue.get("exec_info")), "queue_remaining")
        if remaining is None:
            raise protocol_error("ComfyUI did not report its queue size.")
        return remaining == 0

    async def free_memory(self) -> None:
        if not await self.is_idle():
            raise BackendError(BackendErrorCategory.OTHER, "ComfyUI has queued or active work. Try again when idle.")
        _ = await self._transport.json_request(
            "POST",
            f"{self._api_url}/free",
            payload={"free_memory": True, "unload_models": True},
            expect_json=False,
        )

    @override
    async def discover_models(self) -> ModelDiscovery:
        stats = await self._transport.json_request("GET", f"{self._api_url}/system_stats")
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
            discovery = ModelDiscovery(
                True,
                models,
                server_version=version,
                warnings=warnings,
                workflow_parameters={name: workflow.parameters for name, workflow in workflows.items()},
            )
        except ValueError as exc:
            raise protocol_error("Invalid ComfyUI inventory or version.") from exc
        self._workflows = workflows
        return discovery

    def stream(self, request: GenerationRequest) -> AsyncGenerator[ImageProgress | ImageResult]:
        return self.prepare_image(request).stream

    def prepare_image(self, request: GenerationRequest) -> PreparedImage:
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
        settings = workflow.resolve(request.image_inputs, has_source=request.image_source is not None)
        return PreparedImage(self._generate(request, workflow, settings, self._images), workflow.batch_size(settings))

    async def _generate(
        self,
        request: GenerationRequest,
        workflow: Workflow,
        settings: tuple[ImageSetting, ...],
        images: ImageStorage,
    ) -> AsyncGenerator[ImageProgress | ImageResult]:
        limits = images.limits
        source, crop = request.image_source, request.image_crop
        source_name = None
        if source:
            yield ImageProgress("uploading")
            source_name = await self._upload(images, source, crop)
        graph = workflow.bind_settings(request.messages[0].content, settings, source_name=source_name)
        prompt_id = str(uuid4())
        progress = ComfyProgress(prompt_id, graph)
        async with progress.listen(self._transport):
            self._submitted_workflows[prompt_id] = request.model.model_id
            started = time.monotonic()
            try:
                operation = asyncio.create_task(self._execute(graph, progress))
                async with aclosing(progress.events(operation)) as updates:
                    async for update in updates:
                        yield update
                result = await operation
            finally:
                del self._submitted_workflows[prompt_id]
            generation = ImageGeneration(settings, time.monotonic() - started, source, crop)
        yield ImageProgress("downloading")
        async with images.batch() as store:
            try:
                outputs = _outputs(result, limits)
                attachments: list[ImageAttachment] = []
                remaining = limits.max_batch_bytes
                for output in outputs:
                    limit = min(limits.max_image_bytes, remaining)
                    attachment = await store(await self._download(output, limit), output.filename)
                    remaining -= attachment.size_bytes
                    attachments.append(attachment)
            except ValueError as exc:
                raise protocol_error("ComfyUI returned an invalid image or exceeded the image limits.") from exc
            yield ImageResult(tuple(attachments), generation)

    async def _upload(self, images: ImageStorage, source: ImageAttachment, crop: ImageCrop | None) -> str:
        """Return only a confirmed path named by the bytes sent to ComfyUI."""

        def read_upload() -> tuple[bytes, str]:
            data = images.read_source(source, crop)
            filename = f"{hashlib.sha256(data).hexdigest()}.png" if crop else images.path_for(source).name
            return data, filename

        try:
            async with images.reading(source):
                data, filename = await run_in_worker(read_upload)
        except (ValueError, OSError) as exc:
            detail = (
                "Cannot crop this source. Check the image limits or reattach the original."
                if crop
                else "The source image is missing or damaged."
            )
            raise BackendError(BackendErrorCategory.OTHER, detail) from exc
        form = aiohttp.FormData()
        media_type = ImageMediaType.PNG if crop else source.media_type
        form.add_field("image", data, filename=filename, content_type=media_type.value)
        form.add_field("subfolder", _INPUT_FOLDER)
        session = await self._transport.session()
        try:
            async with session.post(
                f"{self._api_url}/upload/image",
                data=form,
                allow_redirects=False,
                timeout=aiohttp.ClientTimeout(total=STREAM_IDLE_TIMEOUT, sock_connect=CONNECT_TIMEOUT),
            ) as response:
                if response.status != 200:
                    raise protocol_error(f"Source image upload failed (ComfyUI HTTP {response.status}).")
                receipt = json_object(cast(object, await response.json(content_type=None)))
        except TimeoutError as exc:
            raise BackendError(BackendErrorCategory.TIMEOUT, "The source image upload timed out.") from exc
        except (aiohttp.ClientError, ValueError, RecursionError) as exc:
            raise protocol_error("The source image upload failed.") from exc
        if (
            receipt.get("name") != filename
            or receipt.get("subfolder") != _INPUT_FOLDER
            or receipt.get("type") != "input"
        ):
            raise protocol_error("ComfyUI did not confirm the source image.")
        return f"{_INPUT_FOLDER}/{filename}"

    async def _wait_for_job(self, job_url: str, progress: ComfyProgress) -> dict[str, object]:
        """Retry only timed-out status reads, resetting the budget on each successful poll."""
        timeouts = 0
        while True:
            try:
                job = await self._transport.json_request("GET", job_url)
            except BackendError as exc:
                if exc.category is not BackendErrorCategory.TIMEOUT or timeouts >= _STATUS_TIMEOUT_RETRIES:
                    raise
                timeouts += 1
            else:
                timeouts = 0
                if job is None or job.get("id") != progress.prompt_id:
                    raise protocol_error("ComfyUI returned a different job.")
                status = job.get("status")
                if status in ("completed", "failed", "cancelled"):
                    return job
                if status not in _QUEUE_STATUSES:
                    raise protocol_error("ComfyUI returned an unknown job status.")
                progress.poll(pending=status == "pending", queue=self.queue_jobs)
            await asyncio.sleep(_POLL_SECONDS)

    async def _execute(self, graph: Graph, progress: ComfyProgress) -> dict[str, object]:
        prompt_id = progress.prompt_id
        job_url = f"{self._api_url}/jobs/{prompt_id}"
        payload: dict[str, object] = {"prompt": graph, "prompt_id": prompt_id}
        if progress.client_id:
            payload.update(client_id=progress.client_id, extra_data={"preview_method": "auto"})
        accepted = False
        try:
            async with asyncio.timeout(_JOB_TIMEOUT_SECONDS):
                receipt = await complete_before_cancelling(
                    self._transport.json_request(
                        "POST",
                        f"{self._api_url}/prompt",
                        payload=payload,
                        failure=BackendErrorCategory.INCOMPATIBLE,
                    )
                )
                if receipt is None or receipt.get("prompt_id") != prompt_id:
                    raise protocol_error("ComfyUI did not confirm the submitted job ID.")
                if json_object(receipt.get("node_errors", {}), error="ComfyUI returned an invalid workflow receipt."):
                    raise BackendError(
                        BackendErrorCategory.INCOMPATIBLE,
                        "ComfyUI rejected part of the workflow. Check the nodes and models.",
                    )
                accepted = True
                job = await self._wait_for_job(job_url, progress)
        except (asyncio.CancelledError, TimeoutError, BackendError) as exc:
            if not accepted and isinstance(exc, HttpStatusError) and exc.status == 400:
                raise BackendError(
                    exc.category, "ComfyUI rejected the workflow (HTTP 400). Check the nodes and models."
                ) from exc
            # An interrupted submission may have reached the server. Never interrupt other clients.
            try:
                _ = await self._transport.json_request("POST", f"{job_url}/cancel", timeout=_CANCEL_TIMEOUT_SECONDS)
            except BackendError:
                log.warning("ComfyUI cancellation unconfirmed job_id=%s", prompt_id)
            if isinstance(exc, TimeoutError):
                raise BackendError(
                    BackendErrorCategory.TIMEOUT,
                    f"The image job exceeded the {_JOB_TIMEOUT_SECONDS // 60}-minute limit.",
                ) from exc
            if isinstance(exc, BackendError) and (message := _job_request_message(exc, accepted=accepted)):
                raise BackendError(exc.category, message) from exc
            raise
        if job["status"] == "cancelled":
            raise BackendError(BackendErrorCategory.OTHER, "ComfyUI cancelled the image job.")
        if job["status"] == "failed":
            raise _workflow_failure(job.get("execution_error"))
        return json_object(job.get("outputs"), error="ComfyUI returned invalid image outputs.")

    async def _download(self, output: _Output, limit: int) -> bytes:
        if not limit:
            raise protocol_error("ComfyUI output exceeded the batch size limit.")
        session = await self._transport.session()
        params = {"filename": output.filename, "subfolder": output.subfolder, "type": output.kind}
        try:
            async with session.get(
                f"{self._api_url}/view",
                params=params,
                allow_redirects=False,
                timeout=aiohttp.ClientTimeout(total=STREAM_IDLE_TIMEOUT, sock_connect=CONNECT_TIMEOUT),
            ) as response:
                if response.status != 200:
                    raise protocol_error(f"The image download failed (ComfyUI HTTP {response.status}).")
                data = BytesIO()
                async for chunk in response.content.iter_chunked(_DOWNLOAD_CHUNK_BYTES):
                    if data.tell() + len(chunk) > limit:
                        raise protocol_error("ComfyUI output exceeded the image size limit.")
                    _ = data.write(chunk)
                return data.getvalue()
        except TimeoutError as exc:
            raise BackendError(BackendErrorCategory.TIMEOUT, "The image download from ComfyUI timed out.") from exc
        except aiohttp.ClientError as exc:
            raise protocol_error("The image download from ComfyUI failed.") from exc
