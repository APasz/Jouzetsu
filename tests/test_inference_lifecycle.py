"""Lifecycle ownership regressions across scheduling, saving, and shutdown."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import patch

import pytest
from inference_support import Harness, Plan, backend

from jouzetsu.backend_protocol import BackendError, BackendErrorCategory
from jouzetsu.config import SpellingReplacement
from jouzetsu.controllers import PersistenceController
from jouzetsu.inference import ChatBusy, GenerationJob, GenerationMode, JobPhase
from jouzetsu.models import Chat
from jouzetsu.runtime import RuntimePhase
from jouzetsu.state_types import ChatSession


async def failed_response_save(harness: Harness, chat: Chat) -> GenerationJob:
    with patch.object(harness.storage, "save_records", side_effect=OSError("disk full")):
        job = await harness.runtime.generate(chat.id, chat.revision)
        assert job is not None
        await job.wait()
    assert job.phase is JobPhase.SAVE_FAILED
    return job


def test_rejection_retains_safe_diagnostics_without_request_tracebacks() -> None:
    session = ChatSession(Chat())
    try:
        try:
            raise OSError("private transport details")
        except OSError as cause:
            raise BackendError(BackendErrorCategory.OFFLINE, "Backend offline") from cause
    except BackendError as original:
        session.reject(original)
        assert original.__traceback__ is not None and original.__cause__ is not None
        assert session.latest_error is not original
    error = session.latest_error
    assert error is not None and error.category is BackendErrorCategory.OFFLINE
    assert str(error) == "Backend offline"
    assert error.__traceback__ is None and error.__cause__ is None and error.__context__ is None
    assert session.runtime_status.phase is RuntimePhase.OFFLINE
    assert session.job is None and not session.is_generating


def test_discovery_failure_diagnostics_do_not_retain_generation_frames(tmp_path: Path) -> None:
    async def exercise() -> None:
        config = backend()
        h = Harness(tmp_path, (config,))
        chat = await h.chat()
        h.adapters[config.id].online = False
        job = await h.runtime.generate(chat.id, chat.revision)
        assert job is not None
        await job.wait()
        error = h.runtime.discovery_error(config.id)
        assert error is not None and error.category is BackendErrorCategory.OFFLINE
        assert error.__traceback__ is None and error.__cause__ is None and error.__context__ is None
        assert job.phase is JobPhase.FAILED and job.error is not None
        assert str(error) == str(job.error) == "Backend is offline."
        assert await h.runtime.shutdown()

    asyncio.run(exercise())


def test_sessions_derive_live_state_and_release_completed_jobs(tmp_path: Path) -> None:
    async def exercise() -> None:
        config = backend()
        h = Harness(tmp_path, (config,))
        first, second = await h.chat(), await h.chat()
        plan = Plan(text="Live response", reasoning="Live reasoning", hold=True)
        h.adapters[config.id].plans.append(plan)
        running = await h.runtime.generate(first.id, first.revision)
        assert running is not None
        await plan.produced.wait()
        queued = await h.runtime.generate(second.id, second.revision)
        assert queued is not None
        session, waiting = h.registry.get(first.id), h.registry.get(second.id)
        assert session.job is running and waiting.job is queued
        assert session.is_generating and waiting.is_generating
        assert session.generation_task is running.task
        assert waiting.generation_task is None
        assert session.runtime_status is running.status
        assert session.live_response is running.preview
        assert session.live_reasoning == running.live_reasoning == "Live reasoning"
        assert waiting.runtime_status.phase is RuntimePhase.QUEUED
        assert waiting.live_response is None
        with pytest.raises(RuntimeError):
            session.release(queued)
        with pytest.raises(RuntimeError):
            session.release(running)
        assert session.job is running and session.is_generating

        await h.runtime.cancel(second.id)
        assert queued.phase is JobPhase.CANCELLED and queued.done.is_set()
        assert waiting.job is None and not waiting.is_generating
        assert waiting.runtime_status.phase is RuntimePhase.READY
        plan.release.set()
        await running.wait()
        assert running.phase is JobPhase.FINISHED
        assert session.job is None and not session.is_generating
        assert session.generation_task is None
        assert session.live_response is None and session.live_reasoning == ""
        assert session.runtime_status is running.status
        assert h.reload(first).messages[-1].content == "Live response"
        assert await h.runtime.shutdown()

    asyncio.run(exercise())


def test_unicode_response_postprocessing_finishes_and_releases_the_chat(tmp_path: Path) -> None:
    async def exercise() -> None:
        config = backend()
        h = Harness(tmp_path, (config,))
        chat = await h.chat()
        h.persistence.config.generation.british_spelling_replacements = [
            SpellingReplacement("organization", "organisation")
        ]
        h.adapters[config.id].plans.append(Plan(text="organİzation organızation organization"))
        job = await h.runtime.generate(chat.id, chat.revision)
        assert job is not None
        await job.wait()
        assert job.task is not None and job.task.exception() is None
        assert job.phase is JobPhase.FINISHED and job.error is None
        assert h.reload(chat).messages[-1].content == "organİzation organızation organisation"
        assert not h.registry.get(chat.id).is_generating
        assert await h.runtime.shutdown()

    asyncio.run(exercise())


def test_preview_preparation_failure_can_retry_saving_the_retained_output(tmp_path: Path) -> None:
    async def exercise() -> None:
        config = backend()
        h = Harness(tmp_path, (config,))
        chat = await h.chat()
        h.adapters[config.id].plans.append(Plan(text="Retained complete response"))
        with patch("jouzetsu.inference.apply_case_preserving_word_replacements", side_effect=ValueError("bad preview")):
            job = await h.runtime.generate(chat.id, chat.revision)
            assert job is not None
            await job.wait()
        assert job.task is not None and job.task.exception() is None
        assert job.phase is JobPhase.SAVE_FAILED
        assert isinstance(job.save_error, ValueError)
        assert job.text == "Retained complete response"
        assert len(h.reload(chat).messages) == 1
        assert h.registry.get(chat.id).is_generating
        await h.runtime.retry_save(chat.id)
        assert job.phase is JobPhase.FAILED and job.error is not None
        assert h.reload(chat).messages[-1].content == job.text
        assert len(h.adapters[config.id].requests) == 1
        assert not h.registry.get(chat.id).is_generating
        assert await h.runtime.shutdown()

    asyncio.run(exercise())


def test_cancelling_a_save_retry_caller_finishes_publication_before_unlocking(tmp_path: Path) -> None:
    async def exercise() -> None:
        config = backend()
        h = Harness(tmp_path, (config,))
        chat = await h.chat()
        job = await failed_response_save(h, chat)
        entered, release = asyncio.Event(), asyncio.Event()
        save = PersistenceController.save_chat_candidate

        async def delayed_save(controller: PersistenceController, candidate: Chat) -> None:
            entered.set()
            await release.wait()
            await save(controller, candidate)

        with patch.object(PersistenceController, "save_chat_candidate", new=delayed_save):
            retry = asyncio.create_task(h.runtime.retry_save(chat.id))
            try:
                await entered.wait()
                _ = retry.cancel()
                await asyncio.sleep(0)
                assert not retry.done()
                assert job.phase is JobPhase.SAVING and h.registry.get(chat.id).is_generating
                assert len(h.reload(chat).messages) == 1
            finally:
                release.set()
                with pytest.raises(asyncio.CancelledError):
                    await retry
        assert job.phase is JobPhase.FINISHED
        assert h.reload(chat).messages[-1].content == "Reply"
        assert not h.registry.get(chat.id).is_generating
        assert len(h.adapters[config.id].requests) == 1
        assert await h.runtime.shutdown()

    asyncio.run(exercise())


def test_post_save_completion_error_is_not_misreported_as_a_failed_save(tmp_path: Path) -> None:
    async def exercise() -> None:
        config = backend()
        h = Harness(tmp_path, (config,))
        chat = await h.chat()
        job = await failed_response_save(h, chat)
        complete = h.runtime._complete_job  # pyright: ignore[reportPrivateUsage]

        async def fail_after_completion(completing: GenerationJob) -> None:
            await complete(completing)
            raise RuntimeError("completion callback failed")

        with (
            patch.object(h.runtime, "_complete_job", new=fail_after_completion),
            pytest.raises(RuntimeError, match="completion callback failed"),
        ):
            await h.runtime.retry_save(chat.id)
        assert job.phase is JobPhase.FINISHED and job.save_error is None
        assert h.runtime.job(chat.id) is None
        assert h.registry.get(chat.id).latest_error is None
        assert h.reload(chat).messages[-1].content == "Reply"
        assert await h.runtime.shutdown()

    asyncio.run(exercise())


@pytest.mark.parametrize("shutdown", [False, True])
def test_cancel_before_dispatched_task_starts_still_releases_its_resources(tmp_path: Path, shutdown: bool) -> None:
    async def exercise() -> None:
        config = backend()
        h = Harness(tmp_path, (config,))
        chat = await h.chat()
        job = await h.runtime.generate(chat.id, chat.revision)
        assert job is not None and job.task is not None
        assert job.phase is JobPhase.QUEUED
        if shutdown:
            assert await h.runtime.shutdown()
        else:
            await h.runtime.cancel(chat.id)
        assert job.done.is_set() and job.task.done()
        assert job.phase is JobPhase.CANCELLED
        assert not h.registry.get(chat.id).is_generating
        assert not h.adapters[config.id].requests
        assert len(h.reload(chat).messages) == 1
        if not shutdown:
            following = await h.runtime.generate(chat.id, chat.revision)
            assert following is not None
            await following.wait()
            assert following.phase is JobPhase.FINISHED
        assert await h.runtime.shutdown()

    asyncio.run(exercise())


@pytest.mark.parametrize("mode", [GenerationMode.REPLY, GenerationMode.TITLE])
def test_shutdown_during_final_saving_preserves_the_completed_inference_outcome(
    tmp_path: Path, mode: GenerationMode
) -> None:
    async def exercise() -> None:
        config = backend()
        h = Harness(tmp_path, (config,))
        chat = await h.chat()
        h.adapters[config.id].plans.append(Plan(text="Saved result"))
        entered, release = asyncio.Event(), asyncio.Event()
        finish = h.runtime._finish  # pyright: ignore[reportPrivateUsage]

        async def delayed_finish(job: GenerationJob) -> None:
            entered.set()
            await release.wait()
            await finish(job)

        with patch.object(h.runtime, "_finish", new=delayed_finish):
            job = await h.runtime.generate(chat.id, chat.revision, mode)
            assert job is not None
            await entered.wait()
            with patch("jouzetsu.inference._SHUTDOWN_SECONDS", 0):
                assert not await h.runtime.shutdown()
            session = h.registry.get(chat.id)
            assert job.phase is JobPhase.SAVING and not job.cancelled
            assert session.is_generating and session.latest_error is None
            assert not h.adapters[config.id].closed
            release.set()
            await job.wait()
        assert job.phase is JobPhase.FINISHED
        saved = h.reload(chat)
        assert (saved.title if mode.is_title else saved.messages[-1].content) == "Saved result"
        assert await h.runtime.shutdown()

    asyncio.run(exercise())


def test_failed_save_owns_the_chat_but_retry_does_not_reacquire_a_backend_slot(tmp_path: Path) -> None:
    async def exercise() -> None:
        config = backend()
        h = Harness(tmp_path, (config,))
        first, second = await h.chat(), await h.chat()
        h.adapters[config.id].plans.append(
            Plan(error=BackendError(BackendErrorCategory.PROTOCOL, "Interrupted response"))
        )
        failed = await failed_response_save(h, first)
        session = h.registry.get(first.id)
        inference_error = failed.error
        assert inference_error is not None
        assert inference_error.__traceback__ is None
        assert inference_error.__cause__ is None and inference_error.__context__ is None
        assert session.job is failed and session.is_generating
        assert failed.task is not None and failed.task.done()
        assert failed.phase is JobPhase.SAVE_FAILED
        assert isinstance(failed.save_error, OSError)
        assert session.latest_error is not inference_error
        with pytest.raises(RuntimeError):
            session.release(failed)
        await h.runtime.dismiss_error(first.id)
        assert session.latest_error is None and failed.error is inference_error
        assert failed.phase is JobPhase.SAVE_FAILED and session.is_generating
        with pytest.raises(ChatBusy):
            await h.runtime.edit_chat(first.id, first.revision, lambda chat: chat.messages.clear())

        plan = Plan(hold=True)
        h.adapters[config.id].plans.append(plan)
        running = await h.runtime.generate(second.id, second.revision)
        assert running is not None
        await plan.produced.wait()
        entered, release = asyncio.Event(), asyncio.Event()
        save = PersistenceController.save_chat_candidate

        async def delayed_save(controller: PersistenceController, candidate: Chat) -> None:
            entered.set()
            await release.wait()
            await save(controller, candidate)

        with patch.object(PersistenceController, "save_chat_candidate", new=delayed_save):
            retry = asyncio.create_task(h.runtime.retry_save(first.id))
            await entered.wait()
            assert failed.phase is JobPhase.SAVING and failed.save_error is None
            assert session.latest_error is inference_error
            with pytest.raises(ValueError, match="no failed response save"):
                await h.runtime.retry_save(first.id)
            with pytest.raises(ChatBusy):
                await h.runtime.cancel(first.id)
            release.set()
            await retry
        assert failed.phase is JobPhase.FAILED and failed.error is inference_error
        assert session.job is None and not session.is_generating
        assert session.latest_error is inference_error
        assert h.registry.get(second.id).is_generating
        assert len(h.adapters[config.id].requests) == 2
        assert h.reload(first).messages[-1].content == "Reply"
        await h.runtime.dismiss_error(first.id)
        assert session.latest_error is None and session.runtime_status.phase is RuntimePhase.READY
        assert failed.error is inference_error
        plan.release.set()
        await running.wait()
        assert await h.runtime.shutdown()

    asyncio.run(exercise())
