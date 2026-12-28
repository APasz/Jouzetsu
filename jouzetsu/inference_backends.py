"""Backend queue resources and serialised native model maintenance."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import Awaitable, Callable, Generator
from contextlib import aclosing, contextmanager
from dataclasses import dataclass, field
from itertools import chain

from .backend_models import BackendConfig
from .backend_protocol import (
    BackendError,
    BackendErrorCategory,
    BackendHealth,
    InferenceBackend,
    MemoryRelease,
    ModelDiscovery,
    QueueJob,
)
from .inference_jobs import ChatBusy, GenerationJob
from .model_downloads import HuggingFaceModel, ModelDownloadJob
from .runtime import ModelLoadProgress, ModelReady, RuntimePhase


@dataclass(slots=True)
class BackendRuntime:
    adapter: InferenceBackend
    health: BackendHealth = field(default_factory=BackendHealth)
    discovery: ModelDiscovery | None = None
    queue: deque[GenerationJob] = field(default_factory=deque)
    queue_read: asyncio.Task[tuple[QueueJob, ...]] | None = None
    unload_reads: dict[str | None, asyncio.Task[bool]] = field(default_factory=dict)
    active: dict[str, GenerationJob] = field(default_factory=dict)
    management_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    maintenance: int = 0
    last_used: dict[str, float] = field(default_factory=dict)
    unload_retry_at: float = 0.0
    changing_model_id: str | None = None
    releasing_memory: bool = False
    discovery_error: BackendError | None = None
    download_catalog: HuggingFaceModel | None = None
    download_catalog_id: str | None = None
    download: ModelDownloadJob | None = None
    pending_model_deletions: set[str] = field(default_factory=set)

    @property
    def busy(self) -> bool:
        return self.has_work() or self.maintenance > 0 or (self.download is not None and self.download.active)

    def has_work(self, model_id: str | None = None) -> bool:
        """Check queued and running jobs across all chats sharing this backend."""
        if model_id is None:
            return bool(self.queue or self.active)
        return any(job.request.model.model_id == model_id for job in chain(self.queue, self.active.values()))

    def cancel_reads(self) -> tuple[asyncio.Task[object], ...]:
        """Discard outstanding status checks before closing this connection."""
        reads: tuple[asyncio.Task[object], ...] = tuple(self.unload_reads.values())
        if self.queue_read is not None:
            reads += (self.queue_read,)
        for read in reads:
            _ = read.cancel()
        return reads

    def unload_blocked(self, model_id: str | None) -> bool:
        return (
            self.management_lock.locked()
            or (model_id is not None and model_id in self.pending_model_deletions)
            or self.has_work(model_id)
        )

    async def check_unload(self, model_id: str | None) -> bool:
        if model_id is None:
            return isinstance(self.adapter, MemoryRelease) and await self.adapter.is_idle()
        management = self.adapter.model_management
        return management is not None and await management.is_model_loaded(model_id)

    async def prepare_model(
        self, job: GenerationJob, config: BackendConfig, notify: Callable[[], Awaitable[None]]
    ) -> None:
        management = self.adapter.model_management
        if management is None:
            return
        model_id = job.request.model.model_id
        async with self.management_lock:
            if config.model_management is None or config.model_management.automatic_loading:
                _ = await self.load_model(model_id, job=job, notify=notify)
            elif not await management.is_model_loaded(model_id):
                raise BackendError(
                    BackendErrorCategory.LOAD_FAILURE,
                    "The selected model is not loaded and automatic loading is disabled.",
                )

    async def load_model(
        self, model_id: str, *, notify: Callable[[], Awaitable[None]], job: GenerationJob | None = None
    ) -> ModelReady:
        management = self.adapter.model_management
        if management is None:
            raise ValueError("backend does not support model management")
        ready: ModelReady | None = None
        async with aclosing(management.load_model(model_id)) as events:
            async for event in events:
                if job is not None and job.cancelled:
                    raise asyncio.CancelledError
                if ready is not None or (isinstance(event, ModelReady) and event.model_key != model_id):
                    raise BackendError(
                        BackendErrorCategory.LOAD_FAILURE,
                        "The backend returned invalid model loading events.",
                    )
                if isinstance(event, ModelReady):
                    ready = event
                    if job is not None:
                        job.ready = event
                else:
                    # Native servers may finish loading after this client cancels.
                    self.last_used[model_id] = time.monotonic()
                if job is None:
                    await notify()
                elif isinstance(event, ModelLoadProgress):
                    job.update_stage(RuntimePhase.LOADING_MODEL, progress=event.progress)
                    await notify()
        if ready is None:
            raise BackendError(BackendErrorCategory.LOAD_FAILURE, "The backend did not confirm model loading.")
        return ready

    async def unload_model(self, model_id: str, *, idle_before: float | None = None) -> None:
        if idle_before is not None and self.last_used.get(model_id, float("inf")) > idle_before:
            return
        management = self.adapter.model_management
        if management is None:
            raise ValueError("backend does not support model management")
        with self.reserve_model(model_id):
            discovery = await self.adapter.discover_models()
            descriptor = discovery.models_by_id.get(model_id)
            if descriptor is None and idle_before is None:
                raise ValueError("model is not available")
            if descriptor is not None:
                for instance_id in management.unload_targets(descriptor):
                    await management.unload_model(instance_id)

    @contextmanager
    def reserve_model(self, model_id: str) -> Generator[None]:
        """Block new submissions until model maintenance and its state updates finish."""
        if self.has_work(model_id):
            raise ChatBusy("model has queued or active work")
        if self.changing_model_id is not None:
            raise ChatBusy("model maintenance is already in progress")
        self.changing_model_id = model_id
        try:
            yield
            _ = self.last_used.pop(model_id, None)
        finally:
            self.changing_model_id = None
