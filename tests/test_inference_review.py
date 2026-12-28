"""Regression coverage for Gate 2 lifecycle and resource ownership review."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncGenerator
from contextlib import aclosing
from dataclasses import replace
from pathlib import Path
from typing import Literal, override
from unittest.mock import patch

import pytest
from inference_support import FakeBackend, Harness, Plan, backend

from jouzetsu.atomic_write import CommitUncertainError
from jouzetsu.backend_codec import backend_fingerprint
from jouzetsu.backend_models import BackendConfig, ModelRef
from jouzetsu.backend_protocol import (
    BackendError,
    BackendErrorCategory,
    GenerationRequest,
    ModelDiscovery,
)
from jouzetsu.config import AppConfig, ConfigStore
from jouzetsu.inference import (
    ChangeKind,
    ChatBusy,
    GenerationJob,
    GenerationMode,
    JobPhase,
    RevisionConflict,
    RuntimeChange,
)
from jouzetsu.models import ChatJSON
from jouzetsu.runtime import (
    ChatStreamEvent,
    GenerationMetrics,
    ModelLoadProgress,
    ModelReady,
    PredictionComplete,
    PredictionFragment,
    PromptProcessingProgress,
    RuntimePhase,
    RuntimeStatus,
)


@pytest.mark.parametrize("manual", [False, True])
@pytest.mark.parametrize("confirmation", ["missing", "wrong_model", "duplicate", "late_progress"])
def test_loading_requires_one_confirmation_for_the_requested_model(
    tmp_path: Path, manual: bool, confirmation: Literal["missing", "wrong_model", "duplicate", "late_progress"]
) -> None:
    class UnconfirmedBackend(FakeBackend):
        @override
        async def load_model(self, model_id: str) -> AsyncGenerator[ModelLoadProgress | ModelReady]:
            yield ModelLoadProgress(None)
            if confirmation == "wrong_model":
                yield ModelReady("other-model", "Other", 4096)
            elif confirmation == "duplicate":
                yield ModelReady(model_id, "Model", 4096)
                yield ModelReady(model_id, "Model", 4096)
            elif confirmation == "late_progress":
                yield ModelReady(model_id, "Model", 4096)
                yield ModelLoadProgress(1.0)

    async def exercise() -> None:
        config = backend(native=True)
        h = Harness(tmp_path, (config,), adapter_factory=UnconfirmedBackend)
        try:
            if manual:
                with pytest.raises(BackendError) as error:
                    await h.runtime.load_model(ModelRef(config.id, "model"))
                assert error.value.category is BackendErrorCategory.LOAD_FAILURE
            else:
                chat = await h.chat()
                job = await h.runtime.generate(chat.id, chat.revision)
                assert job
                await job.wait()
                assert job.phase is JobPhase.FAILED
                assert job.error and job.error.category is BackendErrorCategory.LOAD_FAILURE
                assert len(chat.messages) == 1
            assert not h.adapters[config.id].requests
        finally:
            assert await h.runtime.shutdown()

    asyncio.run(exercise())


def test_cancelling_model_loading_closes_the_loader_and_runs_the_next_job(tmp_path: Path) -> None:
    async def exercise() -> None:
        entered, closed = asyncio.Event(), asyncio.Event()

        class HeldLoadBackend(FakeBackend):
            def __init__(self, config: BackendConfig) -> None:
                super().__init__(config)
                self.hold_next_load = True

            @override
            async def load_model(self, model_id: str) -> AsyncGenerator[ModelLoadProgress | ModelReady]:
                if self.hold_next_load:
                    self.hold_next_load = False
                    try:
                        yield ModelLoadProgress(None)
                        entered.set()
                        await asyncio.Event().wait()
                    finally:
                        closed.set()
                async with aclosing(super().load_model(model_id)) as events:
                    async for event in events:
                        yield event

        config = backend(native=True)
        h = Harness(tmp_path, (config,), adapter_factory=HeldLoadBackend)
        try:
            first, second = await h.chat(), await h.chat()
            running = await h.runtime.generate(first.id, first.revision)
            assert running
            await asyncio.wait_for(entered.wait(), 1)
            assert h.registry.get(first.id).runtime_status.phase is RuntimePhase.LOADING_MODEL
            queued = await h.runtime.generate(second.id, second.revision)
            assert queued and queued.phase is JobPhase.QUEUED
            await h.runtime.cancel(first.id)
            assert closed.is_set()
            assert running.phase is JobPhase.CANCELLED
            assert len(first.messages) == 1
            await asyncio.wait_for(queued.wait(), 1)
            assert queued.phase is JobPhase.FINISHED
            assert len(h.adapters[config.id].requests) == 1
        finally:
            assert await h.runtime.shutdown()

    asyncio.run(exercise())


@pytest.mark.parametrize("manual", [False, True])
def test_cancelled_loads_remain_eligible_for_idle_unload(tmp_path: Path, manual: bool) -> None:
    async def exercise() -> None:
        entered = asyncio.Event()

        class InterruptedLoadBackend(FakeBackend):
            @override
            async def load_model(self, model_id: str) -> AsyncGenerator[ModelLoadProgress | ModelReady]:
                try:
                    yield ModelLoadProgress(None)
                    entered.set()
                    await asyncio.Event().wait()
                finally:
                    # The remote server finishes despite its client's disconnect.
                    self.loaded = True

        config = backend(native=True)
        assert config.model_management is not None
        config = replace(config, model_management=replace(config.model_management, idle_unload_minutes=1))
        h = Harness(tmp_path, (config,), adapter_factory=InterruptedLoadBackend)
        try:
            if manual:
                task = asyncio.create_task(h.runtime.load_model(ModelRef(config.id, "model")))
                await asyncio.wait_for(entered.wait(), 1)
                _ = task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                chat = await h.chat()
                job = await h.runtime.generate(chat.id, chat.revision)
                assert job is not None
                await asyncio.wait_for(entered.wait(), 1)
                await h.runtime.cancel(chat.id)
                assert job.phase is JobPhase.CANCELLED and job.ready is None
            assert h.adapters[config.id].loaded
            await h.runtime.unload_idle_models(now=float("inf"))
            assert h.adapters[config.id].unloads == ["instance"]
            assert not h.adapters[config.id].loaded
        finally:
            assert await h.runtime.shutdown()

    asyncio.run(exercise())


def test_generation_phases_keep_overall_time_and_reset_only_the_stage_timer(tmp_path: Path) -> None:
    clock = 10.0

    class PhasedBackend(FakeBackend):
        @override
        async def stream(self, request: GenerationRequest) -> AsyncGenerator[ChatStreamEvent]:
            nonlocal clock
            for clock, event in (
                (11.0, ModelLoadProgress(0.25)),
                (12.0, ModelLoadProgress(0.75)),
                (13.0, ModelReady("model", "Model", 4096)),
                (14.0, PromptProcessingProgress(0.5)),
                (15.0, PredictionFragment("Thinking", None, True)),
                (16.0, PredictionFragment("Reply", None, False)),
                (17.0, PredictionFragment(" tail", None, False)),
            ):
                yield event
            yield PredictionComplete(GenerationMetrics(output_tokens=2))

    async def exercise() -> None:
        config = backend()
        h = Harness(tmp_path, (config,), adapter_factory=PhasedBackend)
        chat = await h.chat()
        statuses: list[RuntimeStatus] = []

        async def notify(change: RuntimeChange) -> None:
            if change.chat_id == chat.id:
                statuses.append(h.registry.get(chat.id).runtime_status)

        with (
            patch("jouzetsu.inference.time.monotonic", side_effect=lambda: clock),
            patch.object(h.runtime, "_notify_callback", new=notify),
        ):
            job = await h.runtime.generate(chat.id, chat.revision)
            assert job
            await job.wait()
        assert job.phase is JobPhase.FINISHED
        assert statuses and all(status.started_at == 10.0 for status in statuses)
        loading = [status for status in statuses if status.phase is RuntimePhase.LOADING_MODEL]
        assert [status.progress for status in loading] == [0.25, 0.75]
        assert all(status.phase_started_at == 11.0 for status in loading)
        processing = [status for status in statuses if status.phase is RuntimePhase.PROCESSING_PROMPT]
        assert any(status.phase_started_at == 13.0 and status.progress is None for status in processing)
        assert any(status.phase_started_at == 13.0 and status.progress == 0.5 for status in processing)
        reasoning = [status for status in statuses if status.phase is RuntimePhase.REASONING]
        assert reasoning and all(status.phase_started_at == 15.0 and status.progress is None for status in reasoning)
        generating = [status for status in statuses if status.phase is RuntimePhase.GENERATING]
        assert generating and all(status.phase_started_at == 16.0 for status in generating)
        assert all(status.progress is None for status in generating)
        assert await h.runtime.shutdown()

    asyncio.run(exercise())


class ControlledBackend(FakeBackend):
    def __init__(self, config: BackendConfig) -> None:
        super().__init__(config)
        self.discovery_entered = asyncio.Event()
        self.discovery_release = asyncio.Event()
        self.discovery_release.set()
        self.load_entered = asyncio.Event()
        self.load_release = asyncio.Event()
        self.load_release.set()
        self.stream_closed = asyncio.Event()
        self.streams: list[AsyncGenerator[ChatStreamEvent]] = []
        self.close_error: Exception | None = None

    @override
    async def discover_models(self) -> ModelDiscovery:
        self.discovery_entered.set()
        await self.discovery_release.wait()
        return await super().discover_models()

    @override
    async def load_model(self, model_id: str) -> AsyncGenerator[ModelLoadProgress | ModelReady]:
        self.load_entered.set()
        await self.load_release.wait()
        async for event in super().load_model(model_id):
            yield event

    @override
    def stream(self, request: GenerationRequest) -> AsyncGenerator[ChatStreamEvent]:
        iterator = self._stream(request)
        self.streams.append(iterator)
        return iterator

    async def _stream(self, request: GenerationRequest) -> AsyncGenerator[ChatStreamEvent]:
        try:
            async with aclosing(super().stream(request)) as events:
                async for event in events:
                    yield event
        finally:
            self.stream_closed.set()

    @override
    async def close(self) -> None:
        if self.close_error:
            raise self.close_error
        await super().close()


async def worker_started(event: threading.Event) -> None:
    while not event.is_set():
        await asyncio.sleep(0)


def test_shutdown_drains_user_commit_without_starting_late_generation(
    tmp_path: Path,
) -> None:
    async def exercise() -> None:
        config = backend()
        h = Harness(tmp_path, (config,))
        chat = await h.runtime.create_chat()
        entered, release = threading.Event(), threading.Event()
        original = h.storage.save_records

        def slow(
            records: tuple[ChatJSON, ...],
            *,
            deleted_chat_ids: frozenset[str] = frozenset(),
        ) -> None:
            entered.set()
            assert release.wait(5)
            original(records, deleted_chat_ids=deleted_chat_ids)

        with patch.object(h.storage, "save_records", side_effect=slow):
            sending = asyncio.create_task(h.runtime.send_message(chat.id, 0, "send", "Durable"))
            await worker_started(entered)
            stopping = asyncio.create_task(h.runtime.shutdown())
            await asyncio.sleep(0)
            assert not stopping.done() and not h.adapters[config.id].closed
            release.set()
            sent = await sending
            assert sent.job is None
            assert await stopping
        assert h.reload(chat).messages[0].content == "Durable"
        assert not h.adapters[config.id].requests
        with pytest.raises(RuntimeError, match="shutting down"):
            _ = await h.runtime.generate(chat.id, chat.revision)

    asyncio.run(exercise())


def test_shutdown_waits_for_adapter_replacement_publication(tmp_path: Path) -> None:
    async def exercise() -> None:
        config = backend()
        h = Harness(tmp_path, (config,))
        previous = h.adapters[config.id]
        entered, release = threading.Event(), threading.Event()
        original = ConfigStore.save

        def slow(store: ConfigStore, candidate: AppConfig) -> None:
            entered.set()
            assert release.wait(5)
            original(store, candidate)

        with patch.object(ConfigStore, "save", new=slow):
            update = asyncio.create_task(h.runtime.update_backend(replace(config, base_url="http://changed/v1")))
            await worker_started(entered)
            replacement = h.adapters[config.id]
            stopping = asyncio.create_task(h.runtime.shutdown())
            await asyncio.sleep(0)
            assert not stopping.done() and not replacement.closed
            release.set()
            await update
            assert await stopping
        assert previous.closed and replacement.closed
        assert h.store.load().backends.backend(config.id).base_url == "http://changed/v1"

    asyncio.run(exercise())


def test_unload_readiness_rechecks_work_started_during_discovery(tmp_path: Path) -> None:
    async def exercise() -> None:
        config = backend(native=True)
        adapter = ControlledBackend(config)
        h = Harness(tmp_path, (config,), adapter_factory=lambda _: adapter)
        chat = await h.chat()
        adapter.loaded = True
        await h.runtime.refresh_backend(config.id)
        adapter.discovery_entered.clear()
        adapter.discovery_release.clear()
        model = ModelRef(config.id, "model")
        checking = asyncio.create_task(h.runtime.can_unload(model))
        await adapter.discovery_entered.wait()
        plan = Plan(hold=True)
        adapter.plans.append(plan)
        job = await h.runtime.generate(chat.id, chat.revision)
        assert job
        await asyncio.wait_for(plan.produced.wait(), timeout=3)
        adapter.discovery_release.set()
        try:
            assert not await checking
        finally:
            plan.release.set()
            await job.wait()
            assert await h.runtime.shutdown()

    asyncio.run(exercise())


def test_shutdown_timeout_keeps_resources_open_until_maintenance_finishes(
    tmp_path: Path,
) -> None:
    async def exercise() -> None:
        config = backend()
        adapter = ControlledBackend(config)
        h = Harness(tmp_path, (config,), adapter_factory=lambda _: adapter)
        adapter.discovery_release.clear()
        refresh = asyncio.create_task(h.runtime.refresh_backend(config.id))
        await adapter.discovery_entered.wait()
        with patch("jouzetsu.inference._SHUTDOWN_SECONDS", 0):
            assert not await h.runtime.shutdown()
        assert not adapter.closed
        adapter.discovery_release.set()
        await refresh
        assert await h.runtime.shutdown()
        assert adapter.closed

    asyncio.run(exercise())


def test_unpublished_adapter_is_closed_when_configuration_save_fails(
    tmp_path: Path,
) -> None:
    async def exercise() -> None:
        config = backend()
        h = Harness(tmp_path, (config,))
        previous = h.adapters[config.id]
        with (
            patch.object(ConfigStore, "save", side_effect=OSError("full")),
            pytest.raises(OSError),
        ):
            await h.runtime.update_backend(replace(config, base_url="http://changed/v1"))
        replacement = h.adapters[config.id]
        assert replacement is not previous and replacement.closed
        assert not previous.closed
        assert h.runtime.configuration.backend(config.id) == config
        assert await h.runtime.shutdown()

    asyncio.run(exercise())


def test_cleanup_failure_does_not_reject_an_already_committed_config_change(
    tmp_path: Path,
) -> None:
    async def exercise() -> None:
        config = backend()
        previous = ControlledBackend(config)
        previous.close_error = OSError("cleanup failure")
        h = Harness(tmp_path, (config,), adapter_factory=lambda _: previous)
        await h.runtime.set_default_backend(None)
        h.changes.clear()
        await h.runtime.remove_backend(config.id)
        assert not h.runtime.configuration.backends
        assert RuntimeChange(ChangeKind.CONFIG) in h.changes
        assert not await h.runtime.shutdown()
        previous.close_error = None
        assert await h.runtime.shutdown()
        assert previous.closed

    asyncio.run(exercise())


def test_cancel_during_notification_closes_stream_before_unlocking_chat(
    tmp_path: Path,
) -> None:
    async def exercise() -> None:
        config = backend()
        adapter = ControlledBackend(config)
        h = Harness(tmp_path, (config,), adapter_factory=lambda _: adapter)
        chat = await h.chat()
        notified = asyncio.Event()

        async def notify(change: RuntimeChange) -> None:
            if change.kind is ChangeKind.STATUS and h.registry.get(chat.id).live_response:
                notified.set()
                await asyncio.Event().wait()

        with patch.object(h.runtime, "_notify_callback", new=notify):
            job = await h.runtime.generate(chat.id, chat.revision)
            assert job
            await notified.wait()
            # Let final persistence notifications complete after cancellation.
            h.runtime._notify_callback = lambda_change  # pyright: ignore[reportPrivateUsage]
            await h.runtime.cancel(chat.id)
        assert adapter.stream_closed.is_set()
        assert job.phase is JobPhase.CANCELLED
        assert h.reload(chat).messages[-1].content == "Reply"
        assert await h.runtime.shutdown()

    async def lambda_change(change: RuntimeChange) -> None:
        pass

    asyncio.run(exercise())


def test_save_retry_surfaces_the_new_failure_and_recovery_requirement(
    tmp_path: Path,
) -> None:
    async def exercise() -> None:
        h = Harness(tmp_path, (backend(),))
        chat = await h.chat()
        with patch.object(h.storage, "save_records", side_effect=OSError("first failure")):
            job = await h.runtime.generate(chat.id, chat.revision)
            assert job
            await job.wait()
        error = CommitUncertainError("uncertain retry")
        with (
            patch.object(h.storage, "save_records", side_effect=error),
            pytest.raises(CommitUncertainError),
        ):
            await h.runtime.retry_save(chat.id)
        assert job.save_error is error and job.phase is JobPhase.SAVE_FAILED
        assert "recovery and restart" in str(h.registry.get(chat.id).latest_error)
        await h.runtime.retry_save(chat.id)
        assert await h.runtime.shutdown()

    asyncio.run(exercise())


def test_generation_does_not_race_a_model_unload_during_discovery(
    tmp_path: Path,
) -> None:
    async def exercise() -> None:
        config = backend(native=True)
        adapter = ControlledBackend(config)
        adapter.loaded = True
        h = Harness(tmp_path, (config,), adapter_factory=lambda _: adapter)
        chat = await h.chat()
        adapter.discovery_release.clear()
        unloading = asyncio.create_task(h.runtime.unload_model(ModelRef(config.id, "model")))
        await adapter.discovery_entered.wait()
        assert await h.runtime.generate(chat.id, chat.revision) is None
        assert "undergoing maintenance" in str(h.registry.get(chat.id).latest_error)
        adapter.discovery_release.set()
        await unloading
        assert adapter.unloads == ["instance"] and not adapter.requests
        assert await h.runtime.shutdown()

    asyncio.run(exercise())


def test_idle_unload_rechecks_last_use_after_waiting_for_management(
    tmp_path: Path,
) -> None:
    async def exercise() -> None:
        config = backend(native=True)
        assert config.model_management
        config = replace(
            config,
            model_management=replace(config.model_management, idle_unload_minutes=1),
        )
        adapter = ControlledBackend(config)
        h = Harness(tmp_path, (config,), adapter_factory=lambda _: adapter)
        with patch("jouzetsu.inference.time.monotonic", return_value=0):
            _ = await h.runtime.load_model(ModelRef(config.id, "model"))
        adapter.load_entered.clear()
        adapter.load_release.clear()
        with patch("jouzetsu.inference.time.monotonic", return_value=120):
            loading = asyncio.create_task(h.runtime.load_model(ModelRef(config.id, "model")))
            await adapter.load_entered.wait()
            unloading = asyncio.create_task(h.runtime.unload_idle_models(now=120))
            await asyncio.sleep(0)
            adapter.load_release.set()
            _ = await loading
            await unloading
            assert not adapter.unloads
            await h.runtime.unload_idle_models(now=180)
            assert adapter.unloads == ["instance"]
        assert await h.runtime.shutdown()

    asyncio.run(exercise())


@pytest.mark.parametrize("action", ["load", "unload"])
def test_model_management_checks_fingerprint_after_waiting_for_configuration(
    tmp_path: Path, action: Literal["load", "unload"]
) -> None:
    async def exercise() -> None:
        config = backend(native=True)
        h = Harness(tmp_path, (config,))
        original_adapter = h.adapters[config.id]
        token = backend_fingerprint(config)
        save_entered = asyncio.Event()
        save_release = asyncio.Event()
        save_config = h.persistence.save_config

        async def blocked_save(candidate: AppConfig) -> None:
            save_entered.set()
            await save_release.wait()
            await save_config(candidate)

        async def manage() -> None:
            model = ModelRef(config.id, "model")
            if action == "load":
                _ = await h.runtime.load_model(model, expected_fingerprint=token)
            else:
                await h.runtime.unload_model(model, expected_fingerprint=token)

        with patch.object(type(h.persistence), "save_config", side_effect=blocked_save):
            updating = asyncio.create_task(
                h.runtime.update_backend(replace(config, base_url="http://other.example/v1"))
            )
            await save_entered.wait()
            managing = asyncio.create_task(manage())
            try:
                await asyncio.sleep(0)
                assert not managing.done()
            finally:
                save_release.set()
                await updating
            with pytest.raises(RevisionConflict, match="changed elsewhere"):
                await managing
        for adapter in (original_adapter, h.adapters[config.id]):
            assert not adapter.loads and not adapter.unloads and not adapter.discoveries
        assert await h.runtime.shutdown()

    asyncio.run(exercise())


def test_queued_unload_rechecks_backend_settings_after_waiting_for_load(tmp_path: Path) -> None:
    async def exercise() -> None:
        config = backend(native=True)
        adapter = ControlledBackend(config)
        h = Harness(tmp_path, (config,), adapter_factory=lambda _: adapter)
        model = ModelRef(config.id, "model")
        adapter.load_release.clear()
        loading = asyncio.create_task(h.runtime.load_model(model))
        await adapter.load_entered.wait()
        unloading = asyncio.create_task(h.runtime.unload_model(model, expected_fingerprint=backend_fingerprint(config)))
        try:
            await asyncio.sleep(0)
            assert not unloading.done()
            await h.runtime.update_backend(replace(config, name="Renamed"))
        finally:
            adapter.load_release.set()
            _ = await loading
        with pytest.raises(RevisionConflict, match="changed elsewhere"):
            await unloading
        assert not adapter.unloads
        assert await h.runtime.shutdown()

    asyncio.run(exercise())


def test_concurrent_start_owns_one_monitor_and_one_initial_discovery(
    tmp_path: Path,
) -> None:
    async def exercise() -> None:
        config = backend()
        adapter = ControlledBackend(config)
        h = Harness(tmp_path, (config,), adapter_factory=lambda _: adapter)
        adapter.discovery_release.clear()
        one = asyncio.create_task(h.runtime.start())
        await adapter.discovery_entered.wait()
        two = asyncio.create_task(h.runtime.start())
        await asyncio.sleep(0)
        adapter.discovery_release.set()
        await asyncio.gather(one, two)
        assert adapter.discoveries == 1 and adapter.probes == 0
        assert await h.runtime.shutdown()

    asyncio.run(exercise())


def test_throttled_preview_flushes_even_when_the_backend_pauses(tmp_path: Path) -> None:
    class BurstBackend(ControlledBackend):
        @override
        async def stream(self, request: GenerationRequest) -> AsyncGenerator[ChatStreamEvent]:
            yield ModelReady("model", "Model", 4096)
            yield PredictionFragment("First", None, False)
            yield PredictionFragment(" tail", None, False)
            await asyncio.Event().wait()

    async def exercise() -> None:
        config = backend()
        adapter = BurstBackend(config)
        h = Harness(tmp_path, (config,), adapter_factory=lambda _: adapter)
        chat = await h.chat()
        sleeping, release, published = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def controlled_sleep(delay: float) -> None:
            sleeping.set()
            await release.wait()

        async def notify(change: RuntimeChange) -> None:
            preview = h.registry.get(chat.id).live_response
            if preview and preview.content == "First tail":
                published.set()

        with (
            patch("jouzetsu.inference._STREAM_UPDATE_SECONDS", 60),
            patch("jouzetsu.inference.asyncio.sleep", new=controlled_sleep),
            patch.object(h.runtime, "_notify_callback", new=notify),
        ):
            job = await h.runtime.generate(chat.id, chat.revision)
            assert job
            await sleeping.wait()
            preview = h.registry.get(chat.id).live_response
            assert preview and preview.content == "First"
            release.set()
            await published.wait()
            assert preview.content == "First tail"
            assert len(h.reload(chat).messages) == 1
            await h.runtime.cancel(chat.id)
        assert h.reload(chat).messages[-1].content == "First tail"
        assert await h.runtime.shutdown()

    asyncio.run(exercise())


def test_start_can_retry_after_a_cache_persistence_failure(tmp_path: Path) -> None:
    class UpdatedMetadataBackend(ControlledBackend):
        @override
        async def discover_models(self) -> ModelDiscovery:
            discovery = await super().discover_models()
            return replace(
                discovery,
                models=tuple(replace(model, publisher="new metadata") for model in discovery.models),
            )

    async def exercise() -> None:
        config = backend()
        adapter = UpdatedMetadataBackend(config)
        h = Harness(tmp_path, (config,), adapter_factory=lambda _: adapter)
        with (
            patch.object(ConfigStore, "save", side_effect=OSError("cache storage full")),
            pytest.raises(OSError),
        ):
            await h.runtime.start()
        await h.runtime.start()
        assert h.runtime.configuration.backend(config.id).model("model").descriptor.publisher == "new metadata"
        assert adapter.discoveries == 2
        assert await h.runtime.shutdown()

    asyncio.run(exercise())


def test_finalisation_is_protected_before_its_first_await(tmp_path: Path) -> None:
    async def exercise() -> None:
        h = Harness(tmp_path, (backend(),))
        chat = await h.chat()
        entered, release = asyncio.Event(), asyncio.Event()
        original = h.runtime._finish  # pyright: ignore[reportPrivateUsage]

        async def paused_finish(job: GenerationJob) -> None:
            entered.set()
            await release.wait()
            await original(job)

        with patch.object(h.runtime, "_finish", new=paused_finish):
            job = await h.runtime.generate(chat.id, chat.revision)
            assert job
            await entered.wait()
            assert job.phase is JobPhase.SAVING
            with pytest.raises(ChatBusy):
                await h.runtime.cancel(chat.id)
            release.set()
            await job.wait()
        assert job.phase is JobPhase.FINISHED
        assert h.reload(chat).messages[-1].content == "Reply"
        assert await h.runtime.shutdown()

    asyncio.run(exercise())


@pytest.mark.parametrize("shutdown", [False, True])
def test_cancelled_send_finishes_submission_and_acceptance_after_delayed_save(tmp_path: Path, shutdown: bool) -> None:
    async def exercise() -> None:
        config = backend()
        h = Harness(tmp_path, (config,))
        chat = await h.runtime.create_chat()
        entered, release = threading.Event(), threading.Event()
        original = h.storage.save_records
        plan = Plan(hold=True)
        h.adapters[config.id].plans.append(plan)

        def delayed_save(
            records: tuple[ChatJSON, ...],
            *,
            deleted_chat_ids: frozenset[str] = frozenset(),
        ) -> None:
            entered.set()
            assert release.wait(5)
            original(records, deleted_chat_ids=deleted_chat_ids)

        with patch.object(h.storage, "save_records", side_effect=delayed_save):
            sending = asyncio.create_task(h.runtime.send_message(chat.id, 0, "submission", "Saved once"))
            await worker_started(entered)
            _ = sending.cancel()
            duplicate = None
            stopping = None
            if shutdown:
                stopping = asyncio.create_task(h.runtime.shutdown())
            else:
                duplicate = asyncio.create_task(h.runtime.send_message(chat.id, 0, "submission", "Saved once"))
            await asyncio.sleep(0)
            assert not sending.done()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await sending
            if stopping:
                assert await stopping
                assert not h.adapters[config.id].requests
                assert h.runtime.job(chat.id) is None
            else:
                assert duplicate
                result = await duplicate
                assert result.duplicate and result.job is None
                await plan.produced.wait()
                job = h.runtime.job(chat.id)
                assert job and not job.done.is_set()
                assert len(h.adapters[config.id].requests) == 1
                assert result.message_id == chat.messages[0].id
                plan.release.set()
                await job.wait()
        saved = h.reload(chat)
        assert sum(message.role == "user" for message in saved.messages) == 1
        assert len(saved.submissions) == 1
        assert saved.messages[0].content == "Saved once"
        assert await h.runtime.shutdown()

    asyncio.run(exercise())


@pytest.mark.parametrize("initial", ["Original", "Original\n", "Original\n\n"])
@pytest.mark.parametrize("outcome", ["complete", "cancelled", "interrupted"])
def test_continuation_is_a_separate_message_in_preview_and_storage(
    tmp_path: Path,
    initial: str,
    outcome: Literal["complete", "cancelled", "interrupted"],
) -> None:
    async def exercise() -> None:
        config = backend()
        h = Harness(tmp_path, (config,))
        chat = await h.chat()
        h.adapters[config.id].plans.append(Plan(text=initial))
        first = await h.runtime.generate(chat.id, chat.revision)
        assert first
        await first.wait()
        original = chat.messages[-1]
        plan = Plan(
            text="Continuation",
            hold=True,
            error=BackendError(BackendErrorCategory.TIMEOUT, "Interrupted") if outcome == "interrupted" else None,
        )
        h.adapters[config.id].plans.append(plan)
        job = await h.runtime.generate(chat.id, chat.revision, GenerationMode.CONTINUE)
        assert job
        await plan.produced.wait()
        preview = h.registry.get(chat.id).live_response
        assert preview and preview.content == "Continuation"
        assert job.replacement_id is None
        assert preview.id != original.id
        assert original.content == initial == h.reload(chat).messages[-1].content
        if outcome == "cancelled":
            await h.runtime.cancel(chat.id)
        else:
            plan.release.set()
            await job.wait()
        assert chat.messages[-2] is original and original.content == initial
        assert chat.messages[-1].id == preview.id
        assert chat.messages[-1].content == "Continuation"
        assert len(chat.messages) == 3
        assert h.reload(chat).to_dict() == chat.to_dict()
        assert (
            job.phase
            is {
                "complete": JobPhase.FINISHED,
                "cancelled": JobPhase.CANCELLED,
                "interrupted": JobPhase.FAILED,
            }[outcome]
        )
        assert await h.runtime.shutdown()

    asyncio.run(exercise())


class SlowCancellationBackend(FakeBackend):
    def __init__(self, config: BackendConfig) -> None:
        super().__init__(config)
        self.produced = asyncio.Event()
        self.cancel_received = asyncio.Event()
        self.release = asyncio.Event()
        self.cleanup_entered = asyncio.Event()
        self.cleanup_release = asyncio.Event()
        self.terminated = asyncio.Event()
        self.late_output = True

    @override
    async def stream(self, request: GenerationRequest) -> AsyncGenerator[ChatStreamEvent]:
        if self.requests:
            async with aclosing(super().stream(request)) as events:
                async for event in events:
                    yield event
            return
        self.requests.append(request)
        try:
            yield ModelReady("model", "Model", 4096)
            yield PredictionFragment("Initial partial", None, False)
            self.produced.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self.cancel_received.set()
                await self.release.wait()
                if self.late_output:
                    yield PredictionFragment("Ignored late output", None, False)
        finally:
            self.cleanup_entered.set()
            await self.cleanup_release.wait()
            self.terminated.set()


@pytest.mark.parametrize("late_output", [False, True])
def test_cancellation_is_bounded_and_retains_locks_until_adapter_cleanup_finishes(
    tmp_path: Path,
    late_output: bool,
) -> None:
    async def exercise() -> None:
        config = backend()
        adapter = SlowCancellationBackend(config)
        adapter.late_output = late_output
        h = Harness(tmp_path, (config,), adapter_factory=lambda _: adapter)
        first, second = await h.chat(), await h.chat()
        job = await h.runtime.generate(first.id, first.revision)
        assert job
        await adapter.produced.wait()
        queued = await h.runtime.generate(second.id, second.revision)
        assert queued
        with (
            patch("jouzetsu.inference._CANCELLATION_GRACE_SECONDS", 0),
            pytest.raises(TimeoutError, match="still stopping"),
        ):
            await asyncio.wait_for(h.runtime.cancel(first.id), timeout=1)
        await adapter.cancel_received.wait()
        assert h.registry.get(first.id).is_generating
        assert not job.done.is_set() and queued.phase is JobPhase.QUEUED
        with pytest.raises(ChatBusy):
            await h.runtime.edit_chat(first.id, first.revision, lambda candidate: candidate.messages.clear())
        with pytest.raises(ChatBusy):
            await h.runtime.update_backend(replace(config, enabled=False))
        adapter.release.set()
        await adapter.cleanup_entered.wait()
        assert not adapter.terminated.is_set()
        assert h.registry.get(first.id).is_generating and queued.phase is JobPhase.QUEUED
        assert len(adapter.requests) == 1
        assert len(h.reload(first).messages) == 1
        adapter.cleanup_release.set()
        await job.wait()
        await queued.wait()
        assert adapter.terminated.is_set() and job.phase is JobPhase.CANCELLED
        assert h.reload(first).messages[-1].content == "Initial partial"
        assert h.registry.get(first.id).latest_error is None
        assert len(adapter.requests) == 2
        assert await h.runtime.shutdown()

    asyncio.run(exercise())


def test_shutdown_reports_pending_adapter_without_unlocking_or_closing_it(
    tmp_path: Path,
) -> None:
    async def exercise() -> None:
        config = backend()
        adapter = SlowCancellationBackend(config)
        h = Harness(tmp_path, (config,), adapter_factory=lambda _: adapter)
        chat = await h.chat()
        job = await h.runtime.generate(chat.id, chat.revision)
        assert job
        await adapter.produced.wait()
        with patch("jouzetsu.inference._SHUTDOWN_SECONDS", 0):
            assert not await h.runtime.shutdown()
        await adapter.cancel_received.wait()
        assert not adapter.closed
        assert h.registry.get(chat.id).is_generating and not job.done.is_set()
        adapter.release.set()
        adapter.cleanup_release.set()
        await job.wait()
        assert h.reload(chat).messages[-1].content == "Initial partial"
        assert await h.runtime.shutdown()
        assert adapter.closed

    asyncio.run(exercise())


def test_bounded_stop_keeps_chat_locked_during_slow_final_save(tmp_path: Path) -> None:
    async def exercise() -> None:
        config = backend()
        h = Harness(tmp_path, (config,))
        chat = await h.chat()
        plan = Plan(hold=True)
        h.adapters[config.id].plans.append(plan)
        job = await h.runtime.generate(chat.id, chat.revision)
        assert job
        await plan.produced.wait()
        entered, release = threading.Event(), threading.Event()
        original_save = h.storage.save_records
        original_wait = asyncio.wait

        def delayed_save(
            records: tuple[ChatJSON, ...],
            *,
            deleted_chat_ids: frozenset[str] = frozenset(),
        ) -> None:
            entered.set()
            assert release.wait(5)
            original_save(records, deleted_chat_ids=deleted_chat_ids)

        async def wait_during_save(
            tasks: set[asyncio.Task[None]], *, timeout: float
        ) -> tuple[set[asyncio.Task[None]], set[asyncio.Task[None]]]:
            await worker_started(entered)
            return await original_wait(tasks, timeout=0)

        with (
            patch.object(h.storage, "save_records", side_effect=delayed_save),
            patch("jouzetsu.inference.asyncio.wait", new=wait_during_save),
        ):
            with pytest.raises(TimeoutError, match="still stopping"):
                await h.runtime.cancel(chat.id)
            assert job.phase is JobPhase.SAVING
            assert h.registry.get(chat.id).is_generating
            assert h.registry.get(chat.id).latest_error is None
            assert len(chat.messages) == 1
            release.set()
            await job.wait()
        assert job.phase is JobPhase.CANCELLED
        assert h.reload(chat).messages[-1].content == "Reply"
        assert h.registry.get(chat.id).latest_error is None
        assert await h.runtime.shutdown()

    asyncio.run(exercise())
