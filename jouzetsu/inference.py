"""Server-owned inference jobs, explicit chat commands and per-backend FIFO queues.

This service is the sole owner of chat and configuration mutations.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import Counter
from collections.abc import AsyncGenerator, Awaitable, Callable, Coroutine, Sequence
from contextlib import aclosing, asynccontextmanager, nullcontext
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from enum import Enum
from functools import wraps
from typing import Concatenate
from uuid import uuid4

from .async_workers import complete_before_cancelling, run_in_worker
from .backend_codec import backend_fingerprint
from .backend_models import (
    BackendConfig,
    BackendConfiguration,
    BackendId,
    ChatInferenceSettings,
    GenerationAttribution,
    GenerationProfile,
    ModelRef,
)
from .backend_protocol import (
    MODEL_UNAVAILABLE_MESSAGE,
    BackendError,
    BackendErrorCategory,
    BackendHealth,
    BackendReachability,
    ImagePreparation,
    ImageProgress,
    ImageResult,
    InferenceBackend,
    MemoryRelease,
    ModelAvailability,
    ModelDiscovery,
    ModelDownloads,
    QueueInspection,
    QueueJob,
    UnsafeContextError,
)
from .backends import create_backend
from .config import AppConfig
from .controllers import PersistenceController
from .huggingface import inspect_huggingface_model
from .image_generation import SEED_KEY, ImageInputs
from .image_storage import ImageCleanup, ImageStorage
from .inference_backends import BackendRuntime
from .inference_jobs import ChatBusy, GenerationJob, GenerationMode, JobPhase
from .inference_requests import prepare_image_job, prepare_job, reasoning_fallback
from .model_downloads import (
    DownloadPhase,
    DownloadProgress,
    HuggingFaceModel,
    ModelDownloadJob,
    ModelDownloadRequest,
)
from .models import (
    AspectRatio,
    Chat,
    ChatTitleSource,
    ImageAttachment,
    ImageCrop,
    ImageDraft,
    Message,
    generated_chat_title,
)
from .runtime import (
    ModelDescriptor,
    ModelLoadProgress,
    ModelReady,
    PredictionComplete,
    PredictionFragment,
    PromptProcessingProgress,
    RuntimePhase,
    RuntimeStatus,
)
from .state_registry import ChatRegistry
from .submissions import Submission, submission_fingerprint
from .text_processing import apply_case_preserving_word_replacements

__all__ = [
    "ChangeKind",
    "ChatBusy",
    "GenerationJob",
    "GenerationMode",
    "InferenceRuntime",
    "JobPhase",
    "RevisionConflict",
    "RuntimeChange",
    "SendResult",
]

log = logging.getLogger(__name__)
_POLL_SECONDS = 120.0
_SHUTDOWN_SECONDS = 10.0
_STREAM_UPDATE_SECONDS = 0.05
_CANCELLATION_GRACE_SECONDS = 2.0
_DOWNLOAD_UPDATE_SECONDS = 0.5


class RevisionConflict(ValueError):
    """An edit was based on an older committed document or shared draft."""


class ChangeKind(str, Enum):
    CHAT = "chat"
    DRAFT = "draft"
    STATUS = "status"
    CONFIG = "config"
    BACKENDS = "backends"


@dataclass(frozen=True, slots=True)
class RuntimeChange:
    kind: ChangeKind
    chat_id: str | None = None


@dataclass(frozen=True, slots=True)
class SendResult:
    message_id: str
    duplicate: bool
    job: GenerationJob | None = None
    draft_revision: int | None = None
    draft_cleared: bool = False


async def _ignore_change(change: RuntimeChange) -> None:
    pass


def _command[**P, T](
    method: Callable[Concatenate[InferenceRuntime, P], Awaitable[T]],
) -> Callable[Concatenate[InferenceRuntime, P], Coroutine[object, object, T]]:
    """Drain accepted commands before shutdown closes their resources."""

    @wraps(method)
    async def run(self: InferenceRuntime, *args: P.args, **kwargs: P.kwargs) -> T:
        return await self._run_command(method, *args, **kwargs)  # pyright: ignore[reportPrivateUsage]

    return run


class InferenceRuntime:
    """One owner for shared documents; no operation consults active selection."""

    def __init__(
        self,
        registry: ChatRegistry,
        persistence: PersistenceController,
        *,
        backend_factory: Callable[[BackendConfig], InferenceBackend] | None = None,
        image_storage: ImageStorage | None = None,
        notify: Callable[[RuntimeChange], Awaitable[None]] = _ignore_change,
    ) -> None:
        self.registry = registry
        self.persistence = persistence
        paths = persistence.config.paths
        self._images = image_storage or ImageStorage(paths.images_directory)
        self._images.on_release = self._remove_unused_images
        self._factory: Callable[[BackendConfig], InferenceBackend] = backend_factory or (
            lambda config: create_backend(config, images=self._images, workflows=paths.comfyui_directory)
        )
        self._notify_callback = notify
        self._backends: dict[BackendId, BackendRuntime] = {
            config.id: BackendRuntime(self._factory(config)) for config in self.configuration.backends
        }
        self._chat_locks: dict[str, asyncio.Lock] = {}
        self._config_lock = asyncio.Lock()
        self._closing = False
        self._commands_in_flight = 0
        self._commands_idle = asyncio.Event()
        self._commands_idle.set()
        self._unclosed_adapters: list[InferenceBackend] = []
        self._start_task: asyncio.Task[None] | None = None
        self._observers = 0
        self._refresh_requested = False
        self._monitor_task: asyncio.Task[None] | None = None
        self._activity = asyncio.Event()
        self.persistence.on_chat_write_error = self._draft_write_failed

    async def _run_command[**P, T](
        self,
        method: Callable[Concatenate[InferenceRuntime, P], Awaitable[T]],
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> T:
        if self._closing:
            raise RuntimeError("runtime is shutting down")
        self._commands_in_flight += 1
        self._commands_idle.clear()
        try:
            return await method(self, *args, **kwargs)
        finally:
            self._commands_in_flight -= 1
            if not self._commands_in_flight:
                self._commands_idle.set()

    async def _draft_write_failed(self, error: Exception) -> None:
        await self._notify(ChangeKind.STATUS)

    @property
    def configuration(self) -> BackendConfiguration:
        return self.persistence.config.backends

    def health(self, backend_id: BackendId) -> BackendHealth:
        return self._backends[backend_id].health

    def inventory(self, backend_id: BackendId) -> tuple[ModelDescriptor, ...]:
        """Observed model instances; use health to distinguish current and cached data."""
        discovery = self.discovery(backend_id)
        return discovery.models if discovery is not None else ()

    def discovery(self, backend_id: BackendId) -> ModelDiscovery | None:
        """Return the last successful inventory, including discovery support."""
        return self._backends[backend_id].discovery

    def model_availability(self, model: ModelRef) -> ModelAvailability:
        """Use confirmed deletions or a current, supported inventory to establish absence."""
        runtime = self._backends[model.backend_id]
        if model.model_id in runtime.pending_model_deletions:
            return ModelAvailability.UNAVAILABLE
        discovery = runtime.discovery
        if (
            runtime.health.state is not BackendReachability.ONLINE
            or runtime.discovery_error is not None
            or discovery is None
            or not discovery.supported
        ):
            return ModelAvailability.UNKNOWN
        if model.model_id in discovery.models_by_id:
            return ModelAvailability.AVAILABLE
        config = self.configuration.backend(model.backend_id)
        registered = next((item for item in config.models if item.descriptor.key == model.model_id), None)
        if registered is not None and registered.manually_registered and runtime.adapter.model_management is None:
            return ModelAvailability.UNKNOWN
        return ModelAvailability.UNAVAILABLE

    def connection_summary(self, backend_id: BackendId) -> str:
        """Describe connectivity separately from inventory and default-model availability."""
        config = self.configuration.backend(backend_id)
        runtime = self._backends[backend_id]
        if not config.enabled:
            return "Disabled"
        if runtime.health.state is BackendReachability.OFFLINE:
            return "Offline"
        if runtime.discovery_error is not None:
            return "Inventory unavailable"
        discovery = runtime.discovery
        if discovery is None:
            return "Not checked"
        prefix = "Connected" if runtime.health.state is BackendReachability.ONLINE else "Cached"
        if not discovery.supported:
            return f"{prefix} · discovery unsupported"
        count = len(discovery.models)
        noun = "workflow" if config.kind.generates_images else "model"
        summary = f"{prefix} · {count} {noun}{'' if count == 1 else 's'}"
        if discovery.warnings:
            summary += f" · {len(discovery.warnings)} skipped"
        if (
            config.defaults.model_id is not None
            and self.model_availability(ModelRef(backend_id, config.defaults.model_id)) is ModelAvailability.UNAVAILABLE
        ):
            summary += " · default unavailable"
        return summary

    def _require_available_model(self, model: ModelRef) -> None:
        if self.model_availability(model) is ModelAvailability.UNAVAILABLE:
            raise BackendError(
                BackendErrorCategory.INCOMPATIBLE,
                MODEL_UNAVAILABLE_MESSAGE,
            )

    def discovery_error(self, backend_id: BackendId) -> BackendError | None:
        """Inventory errors remain visible independently of inference availability."""
        return self._backends[backend_id].discovery_error

    def supports_model_downloads(self, backend_id: BackendId) -> bool:
        return self._backends[backend_id].adapter.model_downloads is not None

    def supports_model_deletion(self, backend_id: BackendId) -> bool:
        return self._backends[backend_id].adapter.model_deletion is not None

    def supports_memory_release(self, backend_id: BackendId) -> bool:
        return isinstance(self._backends[backend_id].adapter, MemoryRelease)

    def supports_queue_inspection(self, backend_id: BackendId) -> bool:
        return isinstance(self._backends[backend_id].adapter, QueueInspection)

    def download_catalog(self, backend_id: BackendId) -> HuggingFaceModel | None:
        return self._backends[backend_id].download_catalog

    def download_catalog_id(self, backend_id: BackendId) -> str | None:
        return self._backends[backend_id].download_catalog_id

    def model_download(self, backend_id: BackendId) -> ModelDownloadJob | None:
        return self._backends[backend_id].download

    def job(self, chat_id: str) -> GenerationJob | None:
        return self.registry.get(chat_id).job if chat_id in self.registry else None

    def queue_position(self, job: GenerationJob) -> int | None:
        """One-based position among jobs awaiting local dispatch."""
        queue = self._backends[job.request.model.backend_id].queue
        return next((i for i, item in enumerate(queue, 1) if item is job), None)

    def _reject(self, chat_id: str, error: BackendError) -> None:
        self.registry.get(chat_id).reject(error)

    def _lock(self, chat_id: str) -> asyncio.Lock:
        lock = self._chat_locks.get(chat_id)
        if lock is None:
            lock = asyncio.Lock()
            self._chat_locks[chat_id] = lock
        return lock

    def _editable(self, chat_id: str, expected_revision: int) -> Chat:
        if self._closing:
            raise RuntimeError("runtime is shutting down")
        if type(expected_revision) is not int or expected_revision < 0:
            raise ValueError("revision must be a nonnegative integer")
        session = self.registry.get(chat_id)
        if session.is_generating:
            raise ChatBusy("chat has queued, active or unsaved generation")
        if session.chat.revision != expected_revision:
            raise RevisionConflict("committed chat revision changed")
        return session.chat

    async def _notify(self, kind: ChangeKind, chat_id: str | None = None) -> None:
        try:
            await self._notify_callback(RuntimeChange(kind, chat_id))
        except Exception as exc:  # noqa: BLE001
            # Notification failures cannot turn a durable commit into a rejection.
            log.error("runtime notification failed error_type=%s", type(exc).__name__)

    async def _remove_unused_images(self, released: Sequence[ImageAttachment]) -> ImageCleanup:
        """Only collect files released by this change, after the document is durable."""
        if not released:
            return ImageCleanup.RETAINED
        async with self._images.publication_lock:
            candidates = {image.id: image for image in released}
            for image in self.registry.image_attachments():
                _ = candidates.pop(image.id, None)
                if not candidates:
                    return ImageCleanup.RETAINED
            for image_id in tuple(candidates):
                if self._images.defer_removal_if_busy(image_id):
                    del candidates[image_id]
            if not candidates:
                return ImageCleanup.DEFERRED
            return await complete_before_cancelling(run_in_worker(self._remove_unarchived_images, candidates))

    def _remove_unarchived_images(self, candidates: dict[str, ImageAttachment]) -> ImageCleanup:
        try:
            unused = self.persistence.storage.unarchived_image_ids(candidates)
        except OSError:
            log.exception("could not verify archived image references, keeping files")
            return ImageCleanup.FAILED
        outcome = ImageCleanup.DELETED if unused else ImageCleanup.RETAINED
        for image_id in unused:
            try:
                self._images.remove(candidates[image_id])
            except OSError:
                # Cleanup cannot turn an already committed generation into a failed save.
                log.exception("could not remove unreferenced image image_id=%s", image_id)
                outcome = ImageCleanup.FAILED
        return outcome

    async def _commit(self, chat: Chat, candidate: Chat, *, kind: ChangeKind = ChangeKind.CHAT) -> ImageCleanup:
        async def publish() -> ImageCleanup:
            await self.persistence.save_chat_candidate(candidate)
            displaced = chat.apply(candidate)
            await self._notify(kind, chat.id)
            return await self._remove_unused_images(displaced)

        return await complete_before_cancelling(publish())

    @_command
    async def create_chat(self, template: Chat | None = None) -> Chat:
        if self._closing:
            raise RuntimeError("runtime is shutting down")
        candidate = template.copy() if template is not None else Chat()
        candidate.inference = ChatInferenceSettings.new_chat(self.configuration)

        async def publish() -> None:
            await self.persistence.save_chat_candidate(candidate)
            _ = self.registry.add(
                candidate,
                runtime_status=RuntimeStatus(RuntimePhase.READY),
            )
            await self._notify(ChangeKind.CHAT, candidate.id)

        async with self._lock(candidate.id):
            if candidate.id in self.registry:
                raise ValueError("chat already exists")
            await complete_before_cancelling(publish())
        return candidate

    @_command
    async def edit_chat(self, chat_id: str, expected_revision: int, edit: Callable[[Chat], None]) -> None:
        _ = await self._edit_chat(chat_id, expected_revision, edit)

    @_command
    async def delete_message_image(
        self, chat_id: str, expected_revision: int, message_id: str, index: int, image_id: str
    ) -> ImageCleanup:
        def edit(candidate: Chat) -> None:
            candidate.remove_message_image(message_id, index, image_id)

        return await self._edit_chat(chat_id, expected_revision, edit)

    async def _edit_chat(self, chat_id: str, expected_revision: int, edit: Callable[[Chat], None]) -> ImageCleanup:
        """Apply an explicit committed edit to an isolated candidate under its lock.

        Route handlers supply existing domain methods for editing, merging,
        truncation and chat-wide settings; drafts use their separate command.
        """
        async with self._lock(chat_id):
            chat = self._editable(chat_id, expected_revision)
            candidate = chat.copy()
            edit(candidate)
            if (
                candidate.id != chat.id
                or candidate.draft != chat.draft
                or candidate.draft_images != chat.draft_images
                or candidate.draft_revision != chat.draft_revision
                or candidate.image_draft != chat.image_draft
                or candidate.submissions != chat.submissions
            ):
                raise ValueError("committed edits cannot change chat identity or draft")
            candidate.revision = chat.revision + 1
            candidate.touch()
            candidate.__post_init__()
            for message in candidate.messages:
                message.__post_init__()
            return await self._commit(chat, candidate)

    async def select_backend(self, chat_id: str, expected_revision: int, backend_id: BackendId) -> None:
        def edit(chat: Chat) -> None:
            chat.inference = chat.inference.select_backend(self.configuration, backend_id)

        await self.edit_chat(chat_id, expected_revision, edit)

    async def set_profile(self, chat_id: str, expected_revision: int, profile: GenerationProfile) -> None:
        def edit(chat: Chat) -> None:
            chat.inference = chat.inference.set_profile(profile)

        await self.edit_chat(chat_id, expected_revision, edit)

    async def reset_profile(self, chat_id: str, expected_revision: int) -> None:
        def edit(chat: Chat) -> None:
            chat.inference = chat.inference.reset_to_defaults(self.configuration)

        await self.edit_chat(chat_id, expected_revision, edit)

    @_command
    async def fork_chat(self, chat_id: str, expected_revision: int, message_id: str) -> Chat:
        async with self._lock(chat_id):
            chat = self._editable(chat_id, expected_revision)
            candidate = chat.fork_through(message_id)

            async def publish() -> None:
                await self.persistence.save_chat_candidate(candidate)
                _ = self.registry.add(
                    candidate,
                    runtime_status=RuntimeStatus(RuntimePhase.READY),
                )
                await self._notify(ChangeKind.CHAT, candidate.id)

            await complete_before_cancelling(publish())
            return candidate

    @_command
    async def delete_chat(self, chat_id: str, expected_revision: int) -> None:
        async with self._lock(chat_id):
            chat = self._editable(chat_id, expected_revision)

            async def publish() -> None:
                if chat.draft_images or chat.image_draft_source:
                    await self.persistence.save_chat_candidate(chat)
                await self.persistence.delete_chat(chat_id)
                _ = self.registry.remove(chat_id)
                await self._notify(ChangeKind.CHAT, chat_id)

            await complete_before_cancelling(publish())

    @_command
    async def update_draft(
        self,
        chat_id: str,
        expected_revision: int,
        content: str,
        images: tuple[ImageAttachment, ...] = (),
        *,
        workflow: ModelRef | None = None,
        image_inputs: ImageInputs = (),
        locked_ratio: AspectRatio | None = None,
        source_id: str | None = None,
        uploaded_source: ImageAttachment | None = None,
        crop: ImageCrop | None = None,
    ) -> int:
        """Save either the composer or workflow draft under its own revision."""
        async with self._lock(chat_id):
            if self._closing:
                raise RuntimeError("runtime is shutting down")
            chat = self.registry.get(chat_id).chat
            if type(expected_revision) is not int or expected_revision < 0:
                raise ValueError("draft revision must be a nonnegative integer")
            revision = chat.draft_revision if workflow is None else chat.image_draft_revision
            if revision != expected_revision:
                raise RevisionConflict("shared draft revision changed")
            revision += 1
            if workflow is None:
                if image_inputs or source_id or uploaded_source or locked_ratio or crop:
                    raise ValueError("workflow parameters require an image draft")
                candidate = replace(chat, draft=content, draft_images=images, draft_revision=revision)
            else:
                if images:
                    raise ValueError("an image generation draft cannot contain attachments")
                if uploaded_source and source_id:
                    raise ValueError("select just one source image")
                # An omitted picker preserves the draft. Only an explicit empty selection clears it.
                source = uploaded_source or (
                    chat.image_draft_source if source_id is None else chat.image_source(source_id)
                )
                if source_id is None and uploaded_source is None and crop is None and chat.image_draft:
                    crop = chat.image_draft.crop
                draft = ImageDraft(workflow, content, revision, image_inputs, source, locked_ratio, crop)
                candidate = replace(chat, image_draft=draft)
            if (chat.image_draft_source and chat.image_draft_source != candidate.image_draft_source) or (
                chat.draft_images != candidate.draft_images
                and not set(chat.draft_images).issubset(candidate.draft_images)
            ):
                # Never unlink an attachment while the previous draft can still be restored.
                await self._commit(chat, candidate, kind=ChangeKind.DRAFT)
                return revision
            # Drafts deliberately publish before their coalesced disk write.
            _ = chat.apply(candidate)
            self.persistence.queue_chat_changes((chat,))
            await self._notify(ChangeKind.DRAFT, chat_id)
            return revision

    @_command
    async def flush_drafts(self) -> None:
        await self.persistence.flush_chats()
        await self._notify(ChangeKind.STATUS)

    @_command
    async def send_message(
        self,
        chat_id: str,
        expected_revision: int,
        submission_id: str,
        content: str,
        *,
        images: tuple[ImageAttachment, ...] = (),
        generate: bool = True,
        expected_draft_revision: int | None = None,
    ) -> SendResult:
        fingerprint = submission_fingerprint(content, tuple(image.to_dict() for image in images))
        async with self._lock(chat_id):
            chat = self.registry.get(chat_id).chat
            receipt = next((item for item in chat.submissions if item.id == submission_id), None)
            if receipt is not None:
                if receipt.fingerprint != fingerprint:
                    raise ValueError("submission identifier reused with different content")
                return SendResult(receipt.message_id, True)
            chat = self._editable(chat_id, expected_revision)
            if not content.strip() and not images:
                raise ValueError("message cannot be empty")
            draft_cleared = expected_draft_revision is not None and chat.draft_revision == expected_draft_revision
            # A stale send can leave a newer draft intact. Clearing it must take every attachment.
            if (
                expected_draft_revision is not None
                and images != chat.draft_images
                and (draft_cleared or not Counter(images) <= Counter(chat.draft_images))
            ):
                raise RevisionConflict("draft images changed")
            candidate = chat.copy()
            message = Message(role="user", content=content, images=images)
            candidate.messages.append(message)
            candidate.submissions += (Submission(submission_id, message.id, fingerprint),)
            if draft_cleared:
                candidate.draft = ""
                candidate.draft_images = ()
                candidate.draft_revision += 1
            candidate.revision += 1
            if settings := reasoning_fallback(candidate, self.configuration):
                candidate.inference = settings
            candidate.touch()

            async def commit_submission() -> SendResult:
                await self._commit(chat, candidate)
                async with self._config_lock:
                    job = self._accept(chat, GenerationMode.REPLY) if generate else None
                await self._notify(ChangeKind.STATUS, chat_id)
                return SendResult(message.id, False, job, candidate.draft_revision, draft_cleared)

            # Caller cancellation must not split durable submission from job acceptance.
            return await complete_before_cancelling(commit_submission())

    @_command
    async def generate(
        self,
        chat_id: str,
        expected_revision: int,
        mode: GenerationMode = GenerationMode.REPLY,
    ) -> GenerationJob | None:
        async with self._lock(chat_id):
            chat = self._editable(chat_id, expected_revision)
            async with self._config_lock:
                if not mode.is_title and (settings := reasoning_fallback(chat, self.configuration)):
                    candidate = chat.copy()
                    candidate.inference = settings
                    candidate.revision += 1
                    candidate.touch()
                    await self._commit(chat, candidate)
                job = self._accept(chat, mode)
            await self._notify(ChangeKind.STATUS, chat_id)
            return job

    @_command
    async def generate_image(
        self,
        chat_id: str,
        expected_revision: int,
        workflow: ModelRef,
        prompt: str,
        inputs: ImageInputs = (),
        *,
        source_id: str = "",
        crop: ImageCrop | None = None,
    ) -> GenerationJob:
        async with self._lock(chat_id), self._config_lock:
            chat = self._editable(chat_id, expected_revision)
            job = self._enqueue_image(chat_id, workflow, prompt, inputs, source=chat.image_source(source_id), crop=crop)
        await self._notify(ChangeKind.STATUS, chat_id)
        return job

    @_command
    async def regenerate_image(self, chat_id: str, expected_revision: int, message_id: str) -> GenerationJob:
        """Resolve the original generation under the chat lock, independently of the current draft."""
        async with self._lock(chat_id), self._config_lock:
            chat = self._editable(chat_id, expected_revision)
            message = chat.find_message(message_id)
            if message is None or not message.is_generated_image:
                raise ValueError("select a generated image to regenerate")
            settings = message.image_generation.variation_inputs if message.image_generation else ()
            # Require the captured graph to accept a new seed, including for legacy messages.
            inputs = (*settings, (SEED_KEY, ""))
            job = self._enqueue_image(
                chat_id,
                message.attributions[0].model,
                message.content,
                inputs,
                message.id,
                source=message.image_generation.source if message.image_generation else None,
                crop=message.image_generation.crop if message.image_generation else None,
            )
        await self._notify(ChangeKind.STATUS, chat_id)
        return job

    def _enqueue_image(
        self,
        chat_id: str,
        workflow: ModelRef,
        prompt: str,
        inputs: ImageInputs,
        replacement_id: str | None = None,
        *,
        source: ImageAttachment | None = None,
        crop: ImageCrop | None = None,
    ) -> GenerationJob:
        try:
            config = self.configuration.backend(workflow.backend_id)
            job = prepare_image_job(
                chat_id, config, workflow, prompt, inputs, replacement_id=replacement_id, source=source, crop=crop
            )
        except KeyError as exc:
            raise ValueError("the image workflow is no longer registered") from exc
        self._enqueue(job, config)
        return job

    def _accept(self, chat: Chat, mode: GenerationMode) -> GenerationJob | None:
        if self._closing:
            return self._reject(
                chat.id,
                BackendError(
                    BackendErrorCategory.OTHER,
                    "Generation did not start because the application is shutting down.",
                ),
            )
        try:
            model = chat.inference.selected_model
            if model is None:
                raise BackendError(
                    BackendErrorCategory.INCOMPATIBLE,
                    "Select a backend and model before generating.",
                )
            try:
                config = self.configuration.backend(model.backend_id)
            except KeyError as exc:
                raise BackendError(
                    BackendErrorCategory.INCOMPATIBLE,
                    "The selected backend was removed.",
                ) from exc
            job = prepare_job(chat, mode, config, self.persistence.config.generation)
            self._enqueue(job, config)
            return job
        except BackendError as exc:
            return self._reject(chat.id, exc)
        except KeyError:
            return self._reject(
                chat.id,
                BackendError(
                    BackendErrorCategory.INCOMPATIBLE,
                    "The selected model is not registered on this backend.",
                ),
            )

    def _enqueue(self, job: GenerationJob, config: BackendConfig) -> None:
        model = job.request.model
        runtime = self._backends[model.backend_id]
        if not config.enabled or runtime.health.state is BackendReachability.OFFLINE:
            raise BackendError(BackendErrorCategory.OFFLINE, "The selected backend is offline or disabled.")
        if runtime.releasing_memory or runtime.changing_model_id == model.model_id:
            raise BackendError(
                BackendErrorCategory.LOAD_FAILURE,
                "The selected model is undergoing maintenance. Try again when it finishes.",
            )
        self._require_available_model(model)
        if job.mode is GenerationMode.IMAGE:
            if runtime.discovery_error is not None:
                raise runtime.discovery_error.detached()
            # Capture the selected workflow now. Iteration and HTTP start only after dispatch.
            if isinstance(runtime.adapter, ImagePreparation):
                prepared = runtime.adapter.prepare_image(job.request)
                job.prepared_stream = prepared.stream
                job.image_batch_size = min(prepared.batch_size, self._images.limits.max_images_per_message)
            else:
                job.prepared_stream = runtime.adapter.stream(job.request)
        self.registry.get(job.chat_id).accept(job)
        runtime.queue.append(job)
        self._activity.set()
        self._pump(model.backend_id)

    def _pump(self, backend_id: BackendId) -> None:
        if self._closing:
            return
        runtime = self._backends[backend_id]
        limit = self.configuration.backend(backend_id).concurrency_limit
        while runtime.queue and len(runtime.active) < limit:
            job = runtime.queue.popleft()
            runtime.active[job.id] = job
            job.task = asyncio.create_task(self._run(job))

    async def _prepare_dispatch(self, runtime: BackendRuntime, job: GenerationJob) -> None:
        if job.prepared_stream is None and runtime.health.state is not BackendReachability.ONLINE:
            try:
                await self.refresh_backend(runtime.adapter.id)
            except BackendError as exc:
                if (
                    not job.manually_registered
                    or runtime.adapter.model_management is not None
                    or exc.category is BackendErrorCategory.OFFLINE
                ):
                    raise
        if runtime.health.state is BackendReachability.OFFLINE:
            raise BackendError(BackendErrorCategory.OFFLINE, "The selected backend is offline.")
        if job.prepared_stream is not None:
            # A queued workflow owns its graph, even if the file has since changed or moved.
            job.update_stage(RuntimePhase.GENERATING)
            return
        self._require_available_model(job.request.model)
        config = self.configuration.backend(runtime.adapter.id)
        await runtime.prepare_model(job, config, lambda: self._notify(ChangeKind.STATUS, job.chat_id))
        job.update_stage(RuntimePhase.PROCESSING_PROMPT)

    async def _run(self, job: GenerationJob) -> None:
        runtime = self._backends[job.request.model.backend_id]
        job.start()
        try:
            if job.cancelled:
                raise asyncio.CancelledError
            await self._prepare_dispatch(runtime, job)
            await self._notify(ChangeKind.STATUS, job.chat_id)
            completed = False
            if job.cancelled:
                raise asyncio.CancelledError
            async with aclosing(job.prepared_stream or runtime.adapter.stream(job.request)) as events:
                async for event in events:
                    if job.cancelled:
                        raise asyncio.CancelledError
                    if completed:
                        raise BackendError(
                            BackendErrorCategory.PROTOCOL,
                            "The backend returned events after completion.",
                        )
                    if isinstance(event, ImageProgress):
                        if job.mode is not GenerationMode.IMAGE:
                            raise BackendError(BackendErrorCategory.PROTOCOL, "Unexpected image progress.")
                        if event.preview and (
                            not job.image_progress or event.preview is not job.image_progress.preview
                        ):
                            job.preview_revision += 1
                        job.image_progress = event
                    elif isinstance(event, ImageResult):
                        if job.mode is not GenerationMode.IMAGE:
                            raise BackendError(
                                BackendErrorCategory.PROTOCOL, "Unexpected image result from chat backend."
                            )
                        job.image_output = event
                        completed = True
                    elif job.mode is GenerationMode.IMAGE:
                        raise BackendError(BackendErrorCategory.PROTOCOL, "Expected an image result.")
                    elif isinstance(event, ModelReady):
                        job.ready = event
                        runtime.health = BackendHealth(BackendReachability.ONLINE, datetime.now(UTC))
                        job.update_stage(RuntimePhase.PROCESSING_PROMPT)
                    elif isinstance(event, PredictionFragment):
                        fragments = job.reasoning_fragments if event.is_reasoning else job.text_fragments
                        if not event.is_reasoning or not job.mode.is_title:
                            fragments.append(event.content)
                        if not event.is_reasoning:
                            job.has_text = job.has_text or bool(event.content.strip())
                        phase = RuntimePhase.REASONING if event.is_reasoning else RuntimePhase.GENERATING
                        previous_phase = job.status.phase
                        job.update_stage(phase)
                        if job.mode.is_title:
                            if phase is not previous_phase:
                                await self._notify(ChangeKind.STATUS, job.chat_id)
                            continue
                        job.preview_dirty = True
                        now = time.monotonic()
                        first_text = job.has_text and job.live_response is None
                        if not first_text and now - job.preview_at < _STREAM_UPDATE_SECONDS:
                            if job.preview_task is None:
                                job.preview_task = asyncio.create_task(self._publish_delayed_preview(job))
                            continue
                        self._update_preview(job)
                    elif isinstance(event, PredictionComplete):
                        completed = True
                        job.record_metrics(event.metrics)
                    elif isinstance(event, ModelLoadProgress | PromptProcessingProgress):
                        job.update_stage(
                            RuntimePhase.LOADING_MODEL
                            if isinstance(event, ModelLoadProgress)
                            else RuntimePhase.PROCESSING_PROMPT,
                            progress=event.progress,
                        )
                    await self._notify(ChangeKind.STATUS, job.chat_id)
            if job.cancelled:
                raise asyncio.CancelledError
            if not completed:
                raise BackendError(
                    BackendErrorCategory.PROTOCOL,
                    "The backend disconnected before confirming completion.",
                )
            if not job.has_text and job.image_output is None:
                raise BackendError(
                    BackendErrorCategory.PROTOCOL,
                    "The backend completed without assistant text.",
                )
            if job.mode.is_title:
                try:
                    job.text_fragments = [generated_chat_title(job.text)]
                except ValueError as exc:
                    raise BackendError(
                        BackendErrorCategory.PROTOCOL, "The model returned an empty chat title."
                    ) from exc
        except asyncio.CancelledError:
            _ = job.request_cancel()
        except BackendError as exc:
            job.fail(exc)
            log.error(
                "generation failed backend_id=%s model_id=%s job_id=%s category=%s error=%s",
                runtime.adapter.id,
                job.request.model.model_id,
                job.id,
                exc.category.value,
                exc,
            )
            if isinstance(exc, UnsafeContextError):
                job.has_text = False
            if exc.category is BackendErrorCategory.OFFLINE:
                runtime.health = BackendHealth(BackendReachability.OFFLINE, datetime.now(UTC))
                await self._fail_queued(runtime, exc)
        except Exception as exc:  # noqa: BLE001
            log.error(
                "generation failed backend_id=%s job_id=%s error_type=%s",
                runtime.adapter.id,
                job.id,
                type(exc).__name__,
            )
            job.fail(BackendError(BackendErrorCategory.OTHER, "Generation failed unexpectedly."))
        finally:
            job.image_progress = None
            job.begin_saving()
            # Persistence finishes before cancellation is delivered or locks release.
            try:
                if job.preview_task is not None:
                    preview_task = job.preview_task
                    _ = preview_task.cancel()
                    try:
                        await preview_task
                    except asyncio.CancelledError:
                        pass
                await complete_before_cancelling(self._finish(job))
            finally:
                _ = runtime.active.pop(job.id, None)
                if job.ready is not None:
                    runtime.last_used[job.ready.model_key] = time.monotonic()
                self._pump(runtime.adapter.id)
                self._activity.set()
                job.done.set()

    async def _finish(self, job: GenerationJob) -> None:
        if (job.has_text or job.image_output is not None) and (
            job.mode.is_chat_response or (job.error is None and not job.cancelled)
        ):
            try:
                await self._save_output(job)
            except Exception as exc:  # noqa: BLE001
                await self._retain_unsaved_output(job, exc)
                return
        await self._complete_job(job)

    async def _complete_job(self, job: GenerationJob) -> None:
        """Release a saved job and enqueue first-response naming through the same FIFO."""

        async with self._lock(job.chat_id), self._config_lock:
            released = self._release(job)
            chat = self.registry.get(job.chat_id).chat
            if (
                not self._closing
                and job.mode.is_chat_response
                and job.error is None
                and not job.cancelled
                and chat.title_source is ChatTitleSource.AUTO
            ):
                _ = self._accept(chat, GenerationMode.AUTO_TITLE)
        _ = await self._remove_unused_images(released)
        await self._notify(ChangeKind.STATUS, job.chat_id)

    async def _retain_unsaved_output(self, job: GenerationJob, error: Exception) -> None:
        job.save_failed(error)
        await self._notify(ChangeKind.STATUS, job.chat_id)

    async def _publish_delayed_preview(self, job: GenerationJob) -> None:
        try:
            while job.preview_dirty:
                delay = max(0.0, job.preview_at + _STREAM_UPDATE_SECONDS - time.monotonic())
                await asyncio.sleep(delay)
                if job.preview_dirty:
                    self._update_preview(job)
                    await self._notify(ChangeKind.STATUS, job.chat_id)
        except Exception as exc:  # noqa: BLE001
            log.error(
                "preview publication failed job_id=%s error_type=%s",
                job.id,
                type(exc).__name__,
            )
        finally:
            job.preview_task = None

    def _update_preview(self, job: GenerationJob) -> None:
        job.publish_preview(apply_case_preserving_word_replacements(job.text, job.replacements))

    async def _save_output(self, job: GenerationJob) -> None:
        if job.mode.is_chat_response and (job.preview_dirty or job.live_response is None):
            self._update_preview(job)
        async with self._lock(job.chat_id):
            chat = self.registry.get(job.chat_id).chat
            candidate = replace(chat) if job.mode.is_title else chat.copy()
            if job.mode.is_title:
                candidate.set_generated_title(job.text)
                candidate.revision += 1
                await self._commit(chat, candidate)
                return
            ready = job.ready
            attribution = GenerationAttribution(
                ModelRef(
                    job.request.model.backend_id,
                    ready.model_key if ready else job.request.model.model_id,
                ),
                job.backend_name,
                job.model_name if ready is None or ready.model_key == job.request.model.model_id else ready.model_name,
                ready.instance_id if ready else None,
                None if job.image_output else job.reported_reasoning or job.request.reasoning or "automatic",
            )
            response = replace(
                job.preview,
                images=job.image_output.images if job.image_output else (),
                image_generation=job.image_output.generation if job.image_output else None,
                updated_at=time.time(),
                reasoning=job.reasoning if job.save_reasoning else "",
                attributions=(attribution,),
            )
            if job.image_output is not None:
                job.preview = response
            if job.replacement_id is None:
                candidate.messages.append(response)
            else:
                original = candidate.find_message(job.replacement_id)
                if original is None or original.is_generated_image != (job.mode is GenerationMode.IMAGE):
                    raise RuntimeError("generation replacement target changed while locked")
                if not original.is_generated_image and candidate.messages[-1] is not original:
                    raise RuntimeError("text generation can only replace the latest message")
                response.id = original.id
                response.created_at = original.created_at
                original.apply(response)
            candidate.revision += 1
            candidate.touch()
            await self._commit(chat, candidate)

    def _release(self, job: GenerationJob) -> tuple[ImageAttachment, ...]:
        """Release ownership synchronously. Collect abandoned files outside the scheduler locks."""
        self.registry.get(job.chat_id).release(job)
        if job.task is None:
            job.done.set()
        return tuple(job.image_attachments()) if job.cancelled or job.error else ()

    @_command
    async def retry_save(self, chat_id: str) -> None:
        job = self.job(chat_id)
        if job is None or job.phase is not JobPhase.SAVE_FAILED:
            raise ValueError("chat has no failed response save")
        # Reserve the retry synchronously before its first await.
        job.begin_saving()
        await complete_before_cancelling(self._retry_save(job))

    async def _retry_save(self, job: GenerationJob) -> None:
        try:
            await self._save_output(job)
        except Exception as exc:
            await self._retain_unsaved_output(job, exc)
            raise
        await self._complete_job(job)

    @_command
    async def cancel(self, chat_id: str) -> None:
        job = self.job(chat_id)
        if job is None:
            return
        if job.phase in {JobPhase.SAVING, JobPhase.SAVE_FAILED}:
            raise ChatBusy("response must finish saving")
        runtime = self._backends[job.request.model.backend_id]
        if job in runtime.queue:
            runtime.queue.remove(job)
            _ = job.request_cancel()
            _ = await self._remove_unused_images(self._release(job))
            await self._notify(ChangeKind.STATUS, chat_id)
        elif job.task is not None:
            self._request_cancel(job)
            await self._notify(ChangeKind.STATUS, chat_id)
            _, pending = await asyncio.wait({job.task}, timeout=_CANCELLATION_GRACE_SECONDS)
            if pending:
                message = "Generation is still stopping; the chat remains locked until generation and saving finish."
                job.cancellation_timed_out(message)
                await self._notify(ChangeKind.STATUS, chat_id)
                raise TimeoutError(message)
            await asyncio.shield(job.task)

    @staticmethod
    def _request_cancel(job: GenerationJob) -> None:
        if job.request_cancel() and job.task is not None:
            _ = job.task.cancel()

    @_command
    async def dismiss_error(self, chat_id: str) -> None:
        self.registry.get(chat_id).dismiss_error()
        await self._notify(ChangeKind.CHAT, chat_id)

    async def _fail_queued(self, runtime: BackendRuntime, error: BackendError) -> None:
        failed = tuple(runtime.queue)
        runtime.queue.clear()
        released: list[ImageAttachment] = []
        for job in failed:
            job.fail(error)
            released.extend(self._release(job))
        _ = await self._remove_unused_images(released)
        for job in failed:
            await self._notify(ChangeKind.STATUS, job.chat_id)

    @_command
    async def update_backend(
        self,
        candidate: BackendConfig,
        *,
        expected: BackendConfig | None = None,
        expected_fingerprint: str | None = None,
    ) -> None:
        await complete_before_cancelling(self._update_backend(candidate, expected, expected_fingerprint))

    async def _update_backend(
        self,
        candidate: BackendConfig,
        expected: BackendConfig | None,
        expected_fingerprint: str | None,
    ) -> None:
        async with self._config_lock:
            previous = next(
                (item for item in self.configuration.backends if item.id == candidate.id),
                None,
            )
            self.validate_backend_snapshot(previous, expected_fingerprint)
            if expected is not None and previous != expected:
                raise RevisionConflict("backend configuration changed while editing")
            disruptive = previous is not None and (
                previous.kind,
                previous.base_url,
                previous.enabled,
                previous.concurrency_limit,
                previous.model_management,
                previous.lmstudio_transport,
                previous.ollama_idle_unload_minutes,
                previous.api_key_env,
            ) != (
                candidate.kind,
                candidate.base_url,
                candidate.enabled,
                candidate.concurrency_limit,
                candidate.model_management,
                candidate.lmstudio_transport,
                candidate.ollama_idle_unload_minutes,
                candidate.api_key_env,
            )
            runtime = self._backends.get(candidate.id)
            if disruptive and runtime is not None and runtime.busy:
                raise ChatBusy("backend has queued or active work")
            if previous is not None and previous.kind is not candidate.kind:
                raise ValueError("backend kind cannot change; create a new identity")
            replacement = BackendRuntime(self._factory(candidate)) if runtime is None or disruptive else runtime
            try:
                await self._save_configuration(self.configuration.with_backend(candidate), notify=False)
            except BaseException:
                if replacement is not runtime:
                    await self._close_adapter(replacement.adapter)
                raise
            self._backends[candidate.id] = replacement
            if disruptive and runtime is not None:
                await self._retire_backend(runtime)
            await self._notify(ChangeKind.CONFIG)

    @_command
    async def remove_backend(self, backend_id: BackendId, *, expected_fingerprint: str | None = None) -> None:
        await complete_before_cancelling(self._remove_backend(backend_id, expected_fingerprint))

    async def _remove_backend(self, backend_id: BackendId, expected_fingerprint: str | None) -> None:
        async with self._config_lock:
            self.validate_backend_snapshot(
                next(
                    (backend for backend in self.configuration.backends if backend.id == backend_id),
                    None,
                ),
                expected_fingerprint,
            )
            runtime = self._backends[backend_id]
            if runtime.busy:
                raise ChatBusy("backend has queued or active work")
            candidate = self.configuration.remove_backend(backend_id)
            await self._save_configuration(candidate, notify=False)
            del self._backends[backend_id]
            await self._retire_backend(runtime)
            await self._notify(ChangeKind.CONFIG)

    @_command
    async def set_default_backend(
        self, backend_id: BackendId | None, *, expected_fingerprint: str | None = None
    ) -> None:
        await complete_before_cancelling(self._set_default_backend(backend_id, expected_fingerprint))

    async def _set_default_backend(self, backend_id: BackendId | None, expected_fingerprint: str | None) -> None:
        async with self._config_lock:
            self.validate_backend_snapshot(self.configuration, expected_fingerprint)
            await self._save_configuration(replace(self.configuration, default_backend_id=backend_id))

    @staticmethod
    def validate_backend_snapshot(current: BackendConfig | BackendConfiguration | None, expected: str | None) -> None:
        """Reject stale form state before validation and again under the write lock."""
        if expected is not None and (current is None or backend_fingerprint(current) != expected):
            raise RevisionConflict(
                "Backend settings changed elsewhere. Your edits are preserved; copy them before reloading."
            )

    @_command
    async def update_settings(self, edit: Callable[[AppConfig], None], *, notify: bool = True) -> None:
        """Serialize non-backend settings with backend discovery and configuration writes."""
        async with self._config_lock:
            candidate = deepcopy(self.persistence.config)
            edit(candidate)
            if candidate.paths != self.persistence.config.paths or candidate.backends != self.configuration:
                raise ValueError("backend and path changes require their explicit commands")
            candidate.validate()
            if candidate == self.persistence.config:
                return

            async def publish() -> None:
                await self.persistence.save_config(candidate)
                self.persistence.config.apply(candidate)
                if notify:
                    await self._notify(ChangeKind.CONFIG)

            await complete_before_cancelling(publish())

    async def _save_configuration(self, backends: BackendConfiguration, *, notify: bool = True) -> None:
        """Commit an admitted command, including while shutdown waits for it."""
        candidate = replace(self.persistence.config, backends=backends)
        await self.persistence.save_config(candidate)
        self.persistence.config.apply(candidate)
        if notify:
            await self._notify(ChangeKind.CONFIG)

    @asynccontextmanager
    async def _maintenance(
        self, backend_id: BackendId, *, expected_fingerprint: str | None = None, serialize: bool = True
    ) -> AsyncGenerator[BackendRuntime]:
        async with self._config_lock:
            if self._closing:
                raise RuntimeError("runtime is shutting down")
            snapshot = next((backend for backend in self.configuration.backends if backend.id == backend_id), None)
            self.validate_backend_snapshot(snapshot, expected_fingerprint)
            runtime = self._backends[backend_id]
            runtime.maintenance += 1
        try:
            async with runtime.management_lock if serialize else nullcontext():
                if (
                    expected_fingerprint is not None
                    and (current := self.configuration.backend(backend_id)) is not snapshot
                ):
                    self.validate_backend_snapshot(current, expected_fingerprint)
                yield runtime
        finally:
            runtime.maintenance -= 1

    def _download_provider(self, backend_id: BackendId, runtime: BackendRuntime) -> ModelDownloads:
        if not self.configuration.backend(backend_id).enabled:
            raise ValueError("backend is disabled")
        provider = runtime.adapter.model_downloads
        if provider is None:
            raise ValueError("This backend does not support model downloads.")
        return provider

    @_command
    async def inspect_model_download(
        self, backend_id: BackendId, source: str, *, expected_fingerprint: str | None = None
    ) -> HuggingFaceModel:
        async with self._maintenance(backend_id, expected_fingerprint=expected_fingerprint, serialize=False) as runtime:
            _ = self._download_provider(backend_id, runtime)
            catalog_id = uuid4().hex
            runtime.download_catalog_id = catalog_id
            runtime.download_catalog = None
            try:
                catalog = await inspect_huggingface_model(source)
                if runtime.download_catalog_id != catalog_id:
                    raise RevisionConflict(
                        "A newer repository check superseded this one. Use the latest download choices."
                    )
                runtime.download_catalog = catalog
            finally:
                if runtime.download_catalog_id == catalog_id:
                    await self._notify(ChangeKind.BACKENDS)
        return catalog

    @_command
    async def start_model_download(
        self,
        backend_id: BackendId,
        request: ModelDownloadRequest,
        *,
        expected_fingerprint: str | None = None,
        expected_catalog_id: str | None = None,
    ) -> ModelDownloadJob:
        async with self._maintenance(backend_id, expected_fingerprint=expected_fingerprint, serialize=False) as runtime:
            provider = self._download_provider(backend_id, runtime)
            if runtime.changing_model_id is not None:
                raise ChatBusy("Wait for model maintenance to finish before downloading.")
            previous = runtime.download
            if previous is not None and previous.active:
                if (previous.request.repository, previous.request.quantization) == (
                    request.repository,
                    request.quantization,
                ):
                    return previous
                raise ChatBusy("This backend already has an active model download.")
            catalog = runtime.download_catalog
            if catalog is None or catalog.repository != request.repository:
                raise ValueError("Check this Hugging Face repository before downloading.")
            if expected_catalog_id is not None and expected_catalog_id != runtime.download_catalog_id:
                raise RevisionConflict("The repository check has changed. Review the latest download choices.")
            variant = catalog.variant(request.quantization)
            job = ModelDownloadJob(
                replace(request, ollama_tag=variant.ollama_tag),
                provider.supports_download_cancellation,
                progress=DownloadProgress(total_bytes=variant.size_bytes),
            )
            runtime.download = job
            job.task = asyncio.create_task(self._run_model_download(backend_id, provider, job))
        self._activity.set()
        await self._notify(ChangeKind.BACKENDS)
        return job

    @_command
    async def cancel_model_download(self, backend_id: BackendId, job_id: str) -> None:
        async with self._config_lock:
            job = self._backends[backend_id].download
            if job is None or job.id != job_id:
                raise RevisionConflict("This download has changed. Refresh before cancelling.")
            if not job.active:
                return
            if not job.can_cancel:
                raise ValueError("This backend does not support cancelling downloads through its API.")
            job.progress = replace(job.progress, phase=DownloadPhase.CANCELLING)
            job.request_cancel()
        await self._notify(ChangeKind.BACKENDS)

    async def _run_model_download(self, backend_id: BackendId, provider: ModelDownloads, job: ModelDownloadJob) -> None:
        job.started = True
        completed: DownloadProgress | None = None
        last_notified = 0.0
        published: DownloadProgress | None = None
        try:
            if job.cancel_requested:
                raise asyncio.CancelledError
            async with aclosing(provider.download_model(job.request)) as events:
                async for progress in events:
                    if job.cancel_requested:
                        raise asyncio.CancelledError
                    if completed is not None or progress.phase in {
                        DownloadPhase.FAILED,
                        DownloadPhase.CANCELLED,
                        DownloadPhase.CANCELLING,
                    }:
                        raise BackendError(
                            BackendErrorCategory.PROTOCOL, "The backend returned invalid download events."
                        )
                    if progress.phase is DownloadPhase.COMPLETED:
                        completed = progress
                        job.progress = replace(progress, phase=DownloadPhase.FINALIZING)
                    else:
                        job.progress = progress
                    now = time.monotonic()
                    if job.progress != published and (
                        published is None
                        or job.progress.phase is not published.phase
                        or now - last_notified >= _DOWNLOAD_UPDATE_SECONDS
                    ):
                        await self._notify(ChangeKind.BACKENDS)
                        published = job.progress
                        last_notified = now
            if completed is None:
                raise BackendError(BackendErrorCategory.DOWNLOAD_FAILURE, "The backend did not confirm the download.")
            try:
                if not self._closing:
                    await self.refresh_backend(backend_id)
            except Exception:  # noqa: BLE001
                job.error = "Download completed, but the model list could not be refreshed. Refresh models to retry."
            job.progress = completed
        except asyncio.CancelledError:
            job.progress = completed or replace(job.progress, phase=DownloadPhase.CANCELLED)
            if completed is not None:
                job.error = "Download completed. Refresh models to update the model list."
            elif self._closing:
                job.error = "Download tracking stopped during shutdown; the backend may continue downloading."
        except BackendError as exc:
            job.progress = replace(job.progress, phase=DownloadPhase.FAILED)
            job.error = str(exc)
            log.warning("model download failed backend_id=%s category=%s error=%s", backend_id, exc.category.value, exc)
        except Exception as exc:  # noqa: BLE001
            job.progress = replace(job.progress, phase=DownloadPhase.FAILED)
            job.error = "The model download failed unexpectedly. Check the backend and try again."
            log.error("model download failed backend_id=%s error_type=%s", backend_id, type(exc).__name__)
        finally:
            self._activity.set()
            await self._notify(ChangeKind.BACKENDS)

    @_command
    async def refresh_backend(self, backend_id: BackendId) -> None:
        async with self._maintenance(backend_id) as runtime:
            if not self.configuration.backend(backend_id).enabled:
                return
            try:
                discovery = await runtime.adapter.discover_models()
                changed = runtime.discovery != discovery or runtime.discovery_error is not None
                async with self._config_lock:
                    current = self.configuration.backend(backend_id)
                    merged = current
                    for model in current.models:
                        if model.descriptor.key in runtime.pending_model_deletions:
                            merged = merged.remove_model(model.descriptor.key)
                    merged = merged.merge_discovery(discovery.models)

                    async def publish_discovery() -> None:
                        config_changed = merged != current
                        if config_changed:
                            await self._save_configuration(self.configuration.with_backend(merged), notify=False)
                        runtime.discovery = discovery
                        runtime.health = BackendHealth(BackendReachability.ONLINE, datetime.now(UTC))
                        runtime.discovery_error = None
                        runtime.pending_model_deletions.clear()
                        if config_changed or (changed and current.kind.generates_images):
                            await self._notify(ChangeKind.CONFIG)

                    await complete_before_cancelling(publish_discovery())
                if changed:
                    log.info(
                        "backend discovery backend_id=%s base_url=%s version=%s discovery_supported=%s model_count=%d",
                        backend_id,
                        current.base_url,
                        discovery.server_version or "unknown",
                        discovery.supported,
                        len(discovery.models),
                    )
            except BackendError as exc:
                runtime.discovery_error = exc.detached()
                log.warning(
                    "model discovery failed backend_id=%s category=%s error=%s",
                    backend_id,
                    exc.category.value,
                    exc,
                )
                runtime.health = BackendHealth(
                    BackendReachability.OFFLINE
                    if exc.category is BackendErrorCategory.OFFLINE
                    else BackendReachability.STALE,
                    datetime.now(UTC),
                )
                if runtime.health.state is BackendReachability.OFFLINE:
                    await self._fail_queued(runtime, exc)
                await self._notify(ChangeKind.STATUS)
                raise
        if runtime.health.state is BackendReachability.OFFLINE:
            await self._fail_queued(
                runtime,
                BackendError(
                    BackendErrorCategory.OFFLINE,
                    "The backend went offline while this chat was queued.",
                ),
            )
        await self._notify(ChangeKind.STATUS)

    async def _backend_read[T](self, runtime: BackendRuntime, read: asyncio.Task[T]) -> T | None:
        """One viewer leaving must not cancel another viewer's read. Retired connections have no result."""
        try:
            result = await complete_before_cancelling(read)
        except asyncio.CancelledError:
            if self._closing or self._backends.get(runtime.adapter.id) is not runtime:
                return None
            raise
        return result if not self._closing and self._backends.get(runtime.adapter.id) is runtime else None

    @_command
    async def backend_queue(self, backend_id: BackendId) -> tuple[QueueJob, ...] | None:
        """Share overlapping reads. None means the connection has no accessible queue."""
        async with self._config_lock:
            runtime = self._backends.get(backend_id)
            if (
                self._closing
                or runtime is None
                or not self.configuration.backend(backend_id).enabled
                or not isinstance(runtime.adapter, QueueInspection)
            ):
                return None
            read = runtime.queue_read
            if read is None or read.done():
                read = runtime.queue_read = asyncio.create_task(runtime.adapter.queue_jobs())
        try:
            return await self._backend_read(runtime, read)
        finally:
            if runtime.queue_read is read:
                runtime.queue_read = None

    @_command
    async def can_unload(self, target: ModelRef | BackendId) -> bool:
        """Check a single model or a server-wide cache without locking out generation."""
        backend_id, model_id = (target.backend_id, target.model_id) if isinstance(target, ModelRef) else (target, None)
        async with self._config_lock:
            runtime = self._backends[backend_id]
            if self._closing or not self.configuration.backend(backend_id).enabled or runtime.unload_blocked(model_id):
                return False
            read = runtime.unload_reads.get(model_id)
            if read is None or read.done():
                read = runtime.unload_reads[model_id] = asyncio.create_task(runtime.check_unload(model_id))
        try:
            ready = await self._backend_read(runtime, read)
            return ready is True and not runtime.unload_blocked(model_id)
        finally:
            if runtime.unload_reads.get(model_id) is read:
                del runtime.unload_reads[model_id]

    @_command
    async def free_memory(self, backend_id: BackendId, *, expected_fingerprint: str) -> None:
        """Reserve an idle backend while requesting manual server-wide unloading."""
        async with self._maintenance(backend_id, expected_fingerprint=expected_fingerprint) as runtime:
            if not self.configuration.backend(backend_id).enabled:
                raise ValueError("backend is disabled")
            if not isinstance(runtime.adapter, MemoryRelease):
                raise TypeError("This backend does not support freeing memory.")
            if runtime.has_work():
                raise ChatBusy("backend has queued or active work")
            runtime.releasing_memory = True
            try:
                await complete_before_cancelling(runtime.adapter.free_memory())
            finally:
                runtime.releasing_memory = False

    @_command
    async def delete_model(self, model: ModelRef, *, expected_fingerprint: str | None = None) -> None:
        await complete_before_cancelling(self._delete_model(model, expected_fingerprint))

    async def _delete_model(self, model: ModelRef, expected_fingerprint: str | None) -> None:
        async with self._maintenance(model.backend_id, expected_fingerprint=expected_fingerprint) as runtime:
            current = self.configuration.backend(model.backend_id)
            if not current.enabled:
                raise ValueError("backend is disabled")
            _ = current.model(model.model_id)
            deletion = runtime.adapter.model_deletion
            if deletion is None:
                raise ValueError("This backend does not support deleting model files.")
            if runtime.download is not None and runtime.download.active:
                raise ChatBusy("Wait for the model download to finish before deleting models.")
            with runtime.reserve_model(model.model_id):
                await deletion.delete_model(model.model_id)
                runtime.pending_model_deletions.add(model.model_id)
                if runtime.discovery is not None:
                    runtime.discovery = replace(
                        runtime.discovery,
                        models=tuple(item for item in runtime.discovery.models if item.key != model.model_id),
                    )
                async with self._config_lock:
                    current = self.configuration.backend(model.backend_id)
                    try:
                        await self._save_configuration(
                            self.configuration.with_backend(current.remove_model(model.model_id)), notify=False
                        )
                    except Exception as exc:
                        await self._notify(ChangeKind.BACKENDS)
                        raise BackendError(
                            BackendErrorCategory.DELETE_FAILURE,
                            "The model files were deleted, but its settings could not be saved. Refresh models to retry.",
                        ) from exc
                    runtime.pending_model_deletions.discard(model.model_id)
            await self._notify(ChangeKind.CONFIG)

    @_command
    async def unload_model(
        self, model: ModelRef, *, expected_fingerprint: str | None = None, chat_id: str | None = None
    ) -> None:
        await self._unload_model(model, expected_fingerprint=expected_fingerprint, chat_id=chat_id)

    async def _unload_model(
        self,
        model: ModelRef,
        *,
        idle_before: float | None = None,
        expected_fingerprint: str | None = None,
        chat_id: str | None = None,
    ) -> None:
        async with self._maintenance(model.backend_id, expected_fingerprint=expected_fingerprint) as runtime:
            if not self.configuration.backend(model.backend_id).enabled:
                raise ValueError("backend is disabled")
            if chat_id is not None and (
                chat_id not in self.registry or self.registry.get(chat_id).chat.inference.selected_model != model
            ):
                raise RevisionConflict("The selected chat model changed. Reopen Message actions and try again.")
            await runtime.unload_model(model.model_id, idle_before=idle_before)

    @_command
    async def load_model(self, model: ModelRef, *, expected_fingerprint: str | None = None) -> ModelReady:
        """Explicit native loading also works with automatic loading disabled."""
        async with self._maintenance(model.backend_id, expected_fingerprint=expected_fingerprint) as runtime:
            if not self.configuration.backend(model.backend_id).enabled:
                raise ValueError("backend is disabled")
            try:
                ready = await runtime.load_model(model.model_id, notify=lambda: self._notify(ChangeKind.STATUS))
                runtime.last_used[model.model_id] = time.monotonic()
            finally:
                self._activity.set()
            return ready

    @_command
    async def unload_idle_models(self, *, now: float | None = None) -> None:
        current_time = time.monotonic() if now is None else now
        for config in self.configuration.backends:
            management = config.model_management
            if not config.enabled or management is None or management.idle_unload_minutes is None:
                continue
            runtime = self._backends[config.id]
            if runtime.health.state is BackendReachability.OFFLINE or current_time < runtime.unload_retry_at:
                continue
            for model_id, last_used in tuple(runtime.last_used.items()):
                if current_time - last_used < management.idle_unload_minutes * 60:
                    continue
                model = ModelRef(config.id, model_id)
                try:
                    await self._unload_model(
                        model,
                        idle_before=current_time - management.idle_unload_minutes * 60,
                    )
                except ChatBusy:
                    continue
                except BackendError:
                    runtime.unload_retry_at = current_time + _POLL_SECONDS
                    raise

    def set_observers(self, count: int) -> None:
        if type(count) is not int or count < 0:
            raise ValueError("observer count must be a nonnegative integer")
        if count and not self._observers:
            self._refresh_requested = True
        self._observers = count
        self._activity.set()

    @_command
    async def start(self) -> None:
        if self._start_task is None:
            self._start_task = asyncio.create_task(self._start())
        task = self._start_task
        try:
            await complete_before_cancelling(task)
        except Exception:
            if self._start_task is task:
                self._start_task = None
            raise

    async def _start(self) -> None:
        for config in self.configuration.backends:
            try:
                await self.refresh_backend(config.id)
            except BackendError:
                pass
        if not self._closing:
            self._monitor_task = asyncio.create_task(self._monitor())

    async def _monitor(self) -> None:
        while not self._closing:
            self._activity.clear()
            active = self._observers > 0 or any(runtime.busy for runtime in self._backends.values())
            if active and self._refresh_requested:
                self._refresh_requested = False
                await self._refresh_monitored_backends()
                continue
            if not active:
                for runtime in self._backends.values():
                    if runtime.health.state is BackendReachability.ONLINE:
                        runtime.health = replace(runtime.health, state=BackendReachability.STALE)
                # A local idle-unload deadline may still need servicing.
                deadlines = [
                    max(
                        last + config.model_management.idle_unload_minutes * 60,
                        self._backends[config.id].unload_retry_at,
                    )
                    for config in self.configuration.backends
                    if config.enabled
                    and config.model_management is not None
                    and config.model_management.idle_unload_minutes is not None
                    and self._backends[config.id].health.state is not BackendReachability.OFFLINE
                    for last in self._backends[config.id].last_used.values()
                ]
                if not deadlines:
                    await self._activity.wait()
                    continue
                delay = max(0.1, min(deadlines) - time.monotonic())
            else:
                delay = _POLL_SECONDS
            try:
                await asyncio.wait_for(self._activity.wait(), delay)
            except TimeoutError:
                if active:
                    await self._refresh_monitored_backends()
                try:
                    await self.unload_idle_models()
                except Exception as exc:  # noqa: BLE001
                    log.error("idle unload failed error_type=%s", type(exc).__name__)

    async def _refresh_monitored_backends(self) -> None:
        for config in self.configuration.backends:
            try:
                await self.refresh_backend(config.id)
            except Exception as exc:  # noqa: BLE001
                log.error(
                    "backend refresh failed backend_id=%s error_type=%s",
                    config.id,
                    type(exc).__name__,
                )

    async def shutdown(self) -> bool:
        self._closing = True
        released: list[ImageAttachment] = []
        if self._monitor_task is not None:
            _ = self._monitor_task.cancel()
        for runtime in self._backends.values():
            _ = runtime.cancel_reads()
            if runtime.download is not None and runtime.download.active:
                runtime.download.request_cancel()
            while runtime.queue:
                job = runtime.queue.popleft()
                _ = job.request_cancel()
                released.extend(self._release(job))
            for job in runtime.active.values():
                self._request_cancel(job)
        tasks = [
            job.task for runtime in self._backends.values() for job in runtime.active.values() if job.task is not None
        ]
        tasks.extend(
            runtime.download.task
            for runtime in self._backends.values()
            if runtime.download is not None and runtime.download.task is not None and not runtime.download.task.done()
        )
        if self._monitor_task is not None:
            tasks.append(self._monitor_task)
        try:
            async with asyncio.timeout(_SHUTDOWN_SECONDS):
                _ = await self._remove_unused_images(released)
                await self._commands_idle.wait()
                if tasks:
                    _ = await asyncio.wait(tasks)
                await self.persistence.flush_chats()
                for runtime in self._backends.values():
                    if not any(adapter is runtime.adapter for adapter in self._unclosed_adapters):
                        self._unclosed_adapters.append(runtime.adapter)
                for adapter in tuple(self._unclosed_adapters):
                    await self._close_adapter(adapter)
        except TimeoutError:
            return False
        except Exception as exc:  # noqa: BLE001
            log.error("runtime shutdown failed error_type=%s", type(exc).__name__)
            return False
        return not any(session.is_generating for session in self.registry.sessions) and not self._unclosed_adapters

    async def _retire_backend(self, runtime: BackendRuntime) -> None:
        """Stop an in-flight snapshot before closing a replaced or removed connection."""
        if reads := runtime.cancel_reads():
            _ = await asyncio.wait(reads)
        await self._close_adapter(runtime.adapter)

    async def _close_adapter(self, adapter: InferenceBackend) -> None:
        if not any(item is adapter for item in self._unclosed_adapters):
            self._unclosed_adapters.append(adapter)
        try:
            await adapter.close()
        except Exception as exc:  # noqa: BLE001
            log.error(
                "backend cleanup failed backend_id=%s error_type=%s",
                adapter.id,
                type(exc).__name__,
            )
        else:
            self._unclosed_adapters = [item for item in self._unclosed_adapters if item is not adapter]
