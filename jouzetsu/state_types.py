"""Internal state data structures shared by the application controllers."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .backend_protocol import BackendError, BackendErrorCategory
from .inference_jobs import GenerationJob, JobPhase
from .models import Message
from .runtime import RuntimePhase, RuntimeStatus

if TYPE_CHECKING:
    from .models import Chat


@dataclass(slots=True)
class ChatSession:
    """Mutable runtime state associated with one persisted chat."""

    chat: Chat
    empty_state_message: str = ""
    idle_status: RuntimeStatus = field(default_factory=lambda: RuntimeStatus(RuntimePhase.CHECKING))
    _job: GenerationJob | None = field(default=None, init=False)
    _idle_error: BackendError | None = field(default=None, init=False)

    @property
    def job(self) -> GenerationJob | None:
        return self._job

    @property
    def is_generating(self) -> bool:
        return self._job is not None and self._job.is_active

    @property
    def generation_task(self) -> asyncio.Task[None] | None:
        return self._job.task if self._job is not None else None

    @property
    def runtime_status(self) -> RuntimeStatus:
        return self._job.status if self._job is not None else self.idle_status

    @property
    def live_response(self) -> Message | None:
        return self._job.live_response if self._job is not None else None

    @property
    def live_reasoning(self) -> str:
        return self._job.live_reasoning if self._job is not None else ""

    @property
    def latest_error(self) -> BackendError | None:
        return self._job.latest_error if self._job is not None else self._idle_error

    def accept(self, job: GenerationJob) -> None:
        if self._job is not None or job.phase is not JobPhase.QUEUED or job.chat_id != self.chat.id:
            raise RuntimeError("cannot attach this generation job to the chat")
        self._job = job
        self._idle_error = None

    def release(self, job: GenerationJob) -> None:
        if self._job is not job:
            raise RuntimeError("cannot release a different generation job")
        job.finish()
        # Keep only the small idle result, releasing request history and fragments.
        self.idle_status = job.status
        self._idle_error = job.latest_error
        self._job = None

    def reject(self, error: BackendError) -> None:
        if self._job is not None:
            raise RuntimeError("cannot reject generation while another job owns the chat")
        self._idle_error = error.detached()
        self.idle_status = self.idle_status.with_phase(
            RuntimePhase.OFFLINE if error.category is BackendErrorCategory.OFFLINE else RuntimePhase.ERROR
        )

    def dismiss_error(self) -> None:
        if self._job is not None:
            self._job.dismiss_error()
        else:
            self._idle_error = None
            if self.idle_status.phase in {RuntimePhase.ERROR, RuntimePhase.OFFLINE}:
                self.idle_status = self.idle_status.with_phase(RuntimePhase.READY)
