"""Authoritative lifecycle and transient output for server-owned inference jobs."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncGenerator, Iterator
from dataclasses import dataclass, field, replace
from enum import Enum

from .atomic_write import CommitUncertainError
from .backend_protocol import (
    BackendError,
    BackendErrorCategory,
    BackendEvent,
    GenerationRequest,
    ImageProgress,
    ImageResult,
)
from .config import SpellingReplacement
from .models import ImageAttachment, Message
from .runtime import GenerationMetrics, ModelReady, ReasoningOption, RuntimePhase, RuntimeStatus


class ChatBusy(ValueError):
    """Committed state is protected by a queued, active or unsaved job."""


class GenerationMode(str, Enum):
    REPLY = "reply"
    REGENERATE = "regenerate"
    CONTINUE = "continue"
    TITLE = "title"
    AUTO_TITLE = "auto_title"
    IMAGE = "image"

    @property
    def is_title(self) -> bool:
        return self is GenerationMode.TITLE or self is GenerationMode.AUTO_TITLE

    @property
    def is_chat_response(self) -> bool:
        return not self.is_title and self is not GenerationMode.IMAGE


class JobPhase(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    SAVING = "saving"
    SAVE_FAILED = "save_failed"
    FINISHED = "finished"
    FAILED = "failed"
    CANCELLED = "cancelled"


_ACTIVE_PHASES = frozenset({JobPhase.QUEUED, JobPhase.RUNNING, JobPhase.SAVING, JobPhase.SAVE_FAILED})
_RUNNING_PHASES = frozenset(
    {
        RuntimePhase.LOADING_MODEL,
        RuntimePhase.PROCESSING_PROMPT,
        RuntimePhase.REASONING,
        RuntimePhase.GENERATING,
    }
)


@dataclass(slots=True)
class GenerationJob:
    id: str
    chat_id: str
    request: GenerationRequest
    backend_name: str
    model_name: str
    mode: GenerationMode
    save_reasoning: bool
    replacements: tuple[SpellingReplacement, ...]
    replacement_id: str | None = None
    manually_registered: bool = False
    task: asyncio.Task[None] | None = field(default=None, init=False)
    done: asyncio.Event = field(default_factory=asyncio.Event, init=False)
    ready: ModelReady | None = field(default=None, init=False)
    prepared_stream: AsyncGenerator[BackendEvent] | None = field(default=None, init=False, repr=False)
    image_batch_size: int = field(default=1, init=False)
    image_progress: ImageProgress | None = field(default=None, init=False)
    preview_revision: int = field(default=0, init=False)
    image_output: ImageResult | None = field(default=None, init=False)
    text_fragments: list[str] = field(default_factory=list, init=False)
    reasoning_fragments: list[str] = field(default_factory=list, init=False)
    has_text: bool = field(default=False, init=False)
    preview_at: float = field(default=0.0, init=False)
    preview_dirty: bool = field(default=False, init=False)
    preview_task: asyncio.Task[None] | None = field(default=None, init=False)
    preview: Message = field(init=False)
    _phase: JobPhase = field(default=JobPhase.QUEUED, init=False)
    _status: RuntimeStatus = field(init=False)
    _error: BackendError | None = field(default=None, init=False)
    _save_error: Exception | None = field(default=None, init=False)
    _notice: BackendError | None = field(default=None, init=False)
    _error_dismissed: bool = field(default=False, init=False)
    _cancelled: bool = field(default=False, init=False)
    _preview_reasoning: str = field(default="", init=False)
    _preview_has_text: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        prompt = self.request.messages[0].content if self.mode is GenerationMode.IMAGE else ""
        self.preview = Message(role="assistant", content=prompt)
        queued_at = time.monotonic()
        self._status = RuntimeStatus(
            RuntimePhase.QUEUED,
            self.request.model.model_id,
            self.model_name,
            started_at=queued_at,
            phase_started_at=queued_at,
        )

    @property
    def phase(self) -> JobPhase:
        return self._phase

    @property
    def is_active(self) -> bool:
        """Unsaved output protects the chat even after its backend task ends."""
        return self._phase in _ACTIVE_PHASES

    @property
    def status(self) -> RuntimeStatus:
        return self._status

    @property
    def reported_reasoning(self) -> ReasoningOption | None:
        return self._status.metrics.reasoning_level if self._status.metrics is not None else None

    @property
    def error(self) -> BackendError | None:
        return self._error

    @property
    def save_error(self) -> Exception | None:
        return self._save_error

    @property
    def latest_error(self) -> BackendError | None:
        return None if self._error_dismissed else self._notice or self._error

    @property
    def cancelled(self) -> bool:
        """Cancellation intent survives final saving; it never releases resources."""
        return self._cancelled

    def image_attachments(self) -> Iterator[ImageAttachment]:
        """Keep the captured source and any unsaved results alive independently of draft edits."""
        if self.request.image_source:
            yield self.request.image_source
        yield from self.image_output.images if self.image_output else self.preview.images

    @property
    def text(self) -> str:
        return "".join(self.text_fragments)

    @property
    def reasoning(self) -> str:
        return "".join(self.reasoning_fragments)

    @property
    def live_response(self) -> Message | None:
        return self.preview if self._preview_has_text and not self.mode.is_title else None

    @property
    def live_reasoning(self) -> str:
        return self._preview_reasoning

    def _require_phase(self, *phases: JobPhase) -> None:
        if self._phase not in phases:
            raise RuntimeError(f"job in {self._phase.value} cannot perform this transition")

    def _transition(self, phase: JobPhase, status_phase: RuntimePhase) -> None:
        self._phase = phase
        self._status = self._status.with_phase(status_phase)

    def start(self) -> None:
        self._require_phase(JobPhase.QUEUED)
        self._transition(JobPhase.RUNNING, RuntimePhase.STOPPING if self.cancelled else RuntimePhase.STARTING)

    def update_stage(self, phase: RuntimePhase, *, progress: float | None = None) -> None:
        self._require_phase(JobPhase.RUNNING)
        if phase not in _RUNNING_PHASES:
            raise ValueError("invalid inference stage")
        if not self.cancelled:
            self._status = self._status.with_phase(phase, progress=progress)

    def record_metrics(self, metrics: GenerationMetrics) -> None:
        self._require_phase(JobPhase.RUNNING)
        self._status = replace(self._status, metrics=metrics)

    def fail(self, error: BackendError) -> None:
        self._require_phase(JobPhase.QUEUED, JobPhase.RUNNING)
        self._error = error.detached()
        self._error_dismissed = False

    def request_cancel(self) -> bool:
        """Return whether the running task should receive its first cancellation."""
        if self._phase not in {JobPhase.QUEUED, JobPhase.RUNNING} or self.cancelled:
            return False
        self._cancelled = True
        if self._phase is JobPhase.RUNNING:
            self._status = self._status.with_phase(RuntimePhase.STOPPING)
            return True
        # A dispatched task must enter its try/finally before it can be cancelled.
        return False

    def cancellation_timed_out(self, message: str) -> None:
        if self._phase is JobPhase.RUNNING and self.cancelled:
            self._notice = BackendError(BackendErrorCategory.TIMEOUT, message)
            self._error_dismissed = False

    def begin_saving(self) -> None:
        self._require_phase(JobPhase.RUNNING, JobPhase.SAVE_FAILED)
        self._save_error = None
        self._notice = None
        self._error_dismissed = False
        self._transition(JobPhase.SAVING, self._status.phase)

    def save_failed(self, error: Exception) -> None:
        self._require_phase(JobPhase.SAVING)
        self._save_error = error
        output = "chat title" if self.mode.is_title else "response"
        self._notice = BackendError(
            BackendErrorCategory.OTHER,
            f"The {output} save could not be confirmed. Storage recovery and restart are required; "
            f"the {output} remains in memory."
            if isinstance(error, CommitUncertainError)
            else f"The {output} could not be saved. Retry saving before editing this chat.",
        )
        self._error_dismissed = False
        self._transition(JobPhase.SAVE_FAILED, RuntimePhase.ERROR)

    def finish(self) -> None:
        self._require_phase(JobPhase.QUEUED, JobPhase.SAVING)
        if self._phase is JobPhase.QUEUED and not (self.cancelled or self.error):
            raise RuntimeError("queued jobs can only finish after cancellation or failure")
        self._notice = None
        self.prepared_stream = None
        phase = JobPhase.CANCELLED if self.cancelled else JobPhase.FAILED if self.error else JobPhase.FINISHED
        self._transition(phase, RuntimePhase.ERROR if self.error else RuntimePhase.READY)

    def dismiss_error(self) -> None:
        self._error_dismissed = True

    def publish_preview(self, content: str) -> None:
        self._require_phase(JobPhase.RUNNING, JobPhase.SAVING)
        self.preview_dirty = False
        self.preview_at = time.monotonic()
        self._preview_reasoning = self.reasoning
        if self.has_text:
            self.preview.content = content
            self._preview_has_text = True

    async def wait(self) -> None:
        """Wait for inference/finalisation, including save failure, without cancelling it."""
        await self.done.wait()
