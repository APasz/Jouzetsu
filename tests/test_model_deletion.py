"""Backend-owned deletion, protected mutations, and retained chat history."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from aiohttp import web
from inference_support import FakeBackend, Harness, Plan, backend
from test_backends import server
from web_support import close_web_application, csrf_headers, noop, transport

from jouzetsu.backend_codec import backend_fingerprint
from jouzetsu.backend_models import BackendConfig, BackendKind, ModelRef, RegisteredModel
from jouzetsu.backend_protocol import (
    BackendError,
    BackendErrorCategory,
    ModelAvailability,
    ModelDeletion,
    ModelDiscovery,
    ModelDownloads,
)
from jouzetsu.backends import create_backend
from jouzetsu.inference import ChatBusy
from jouzetsu.model_downloads import (
    DownloadPhase,
    DownloadProgress,
    GGUFVariant,
    HuggingFaceModel,
    ModelDownloadRequest,
)
from jouzetsu.ollama_backend import OllamaBackend
from jouzetsu.runtime import ModelDescriptor
from jouzetsu.state import AppState
from jouzetsu.web.application import WebApplication


class DeletionBackend(FakeBackend):
    def __init__(self, config: BackendConfig) -> None:
        super().__init__(config)
        self.deleted: list[str] = []
        self.delete_error: BackendError | None = None
        self.delete_started = asyncio.Event()
        self.delete_release = asyncio.Event()
        self.delete_release.set()
        self.download_started = asyncio.Event()
        self.descriptors = tuple(model.descriptor for model in config.models)

    @property
    def model_downloads(self) -> ModelDownloads:
        return self

    @property
    def supports_download_cancellation(self) -> bool:
        return True

    async def download_model(self, request: ModelDownloadRequest) -> AsyncGenerator[DownloadProgress]:
        self.download_started.set()
        yield DownloadProgress(DownloadPhase.DOWNLOADING, 0, 100)
        await asyncio.Event().wait()

    @property
    def model_deletion(self) -> ModelDeletion:
        return self

    async def delete_model(self, model_id: str) -> None:
        self.delete_started.set()
        await self.delete_release.wait()
        if self.delete_error is not None:
            raise self.delete_error
        self.deleted.append(model_id)

    async def discover_models(self) -> ModelDiscovery:
        discovery = await super().discover_models()
        return replace(discovery, models=tuple(model for model in self.descriptors if model.key not in self.deleted))


@pytest.mark.parametrize("status", [200, 404, 500])
def test_ollama_deletion_accepts_empty_success_and_keeps_errors_safe(status: int) -> None:
    async def exercise() -> None:
        calls: list[tuple[str, str, object]] = []

        async def handler(request: web.Request) -> web.Response:
            calls.append((request.method, request.path, await request.json()))
            return web.Response(status=status, text="" if status == 200 else "PRIVATE_BACKEND_PATH")

        async with server(handler) as url:
            adapter = OllamaBackend(BackendConfig.create(BackendKind.OLLAMA, "Ollama", url))
            try:
                assert adapter.model_deletion is adapter
                if status == 200:
                    await adapter.delete_model("hf.co/owner/model:Q4_K_M-imat")
                else:
                    with pytest.raises(BackendError) as error:
                        await adapter.delete_model("hf.co/owner/model:Q4_K_M-imat")
                    assert error.value.category is BackendErrorCategory.DELETE_FAILURE
                    assert "PRIVATE_BACKEND_PATH" not in str(error.value)
                assert calls == [("DELETE", "/v1/api/delete", {"model": "hf.co/owner/model:Q4_K_M-imat"})]
            finally:
                await adapter.close()

    asyncio.run(exercise())


@pytest.mark.parametrize("kind", [BackendKind.LM_STUDIO, BackendKind.OPENAI_COMPATIBLE])
def test_backends_without_deletion_do_not_advertise_it(kind: BackendKind) -> None:
    async def exercise() -> None:
        adapter = create_backend(BackendConfig.create(kind, "Backend", "http://localhost:1234/v1"))
        try:
            assert adapter.model_deletion is None
        finally:
            await adapter.close()

    asyncio.run(exercise())


def test_deletion_removes_inventory_and_default_but_preserves_chats(tmp_path: Path) -> None:
    async def exercise() -> None:
        config = backend()
        harness = Harness(tmp_path, (config,), adapter_factory=DeletionBackend)
        runtime = harness.runtime
        adapter = harness.adapters[config.id]
        assert isinstance(adapter, DeletionBackend)
        try:
            chat = await harness.chat()
            history = chat.to_dict()
            await runtime.refresh_backend(config.id)
            await runtime.delete_model(ModelRef(config.id, "model"), expected_fingerprint=backend_fingerprint(config))
            assert adapter.deleted == ["model"]
            assert runtime.configuration.backend(config.id).models == ()
            assert runtime.configuration.backend(config.id).defaults.model_id is None
            assert runtime.inventory(config.id) == ()
            assert runtime.model_availability(ModelRef(config.id, "model")) is ModelAvailability.UNAVAILABLE
            assert chat.to_dict() == history
            assert harness.reload(chat).to_dict() == history
            assert harness.store.load().backends.backend(config.id).models == ()
            await runtime.refresh_backend(config.id)
            assert runtime.configuration.backend(config.id).models == ()
        finally:
            assert await runtime.shutdown()

    asyncio.run(exercise())


def test_deletion_failure_retains_configuration_and_allows_retry(tmp_path: Path) -> None:
    async def exercise() -> None:
        config = backend()
        harness = Harness(tmp_path, (config,), adapter_factory=DeletionBackend)
        runtime = harness.runtime
        adapter = harness.adapters[config.id]
        assert isinstance(adapter, DeletionBackend)
        try:
            await runtime.refresh_backend(config.id)
            adapter.delete_error = BackendError(BackendErrorCategory.DELETE_FAILURE, "Deletion failed.")
            with pytest.raises(BackendError, match="Deletion failed"):
                await runtime.delete_model(ModelRef(config.id, "model"))
            assert runtime.configuration.backend(config.id) == config
            assert len(runtime.inventory(config.id)) == 1
            adapter.delete_error = None
            await runtime.delete_model(ModelRef(config.id, "model"))
            assert adapter.deleted == ["model"]
        finally:
            assert await runtime.shutdown()

    asyncio.run(exercise())


@pytest.mark.parametrize("discovered", [False, True])
def test_failed_settings_save_keeps_model_unavailable_and_refresh_retries_cleanup(
    tmp_path: Path, discovered: bool
) -> None:
    async def exercise() -> None:
        config = backend()
        harness = Harness(tmp_path, (config,), adapter_factory=DeletionBackend)
        runtime = harness.runtime
        try:
            if discovered:
                await runtime.refresh_backend(config.id)
            with (
                patch.object(type(harness.persistence), "save_config", AsyncMock(side_effect=OSError("PRIVATE_PATH"))),
                pytest.raises(BackendError, match="model files were deleted") as error,
            ):
                await runtime.delete_model(ModelRef(config.id, "model"))
            assert "PRIVATE_PATH" not in str(error.value)
            assert runtime.inventory(config.id) == ()
            assert runtime.model_availability(ModelRef(config.id, "model")) is ModelAvailability.UNAVAILABLE
            adapter = harness.adapters[config.id]
            adapter.online = False
            with pytest.raises(BackendError):
                await runtime.refresh_backend(config.id)
            assert runtime.model_availability(ModelRef(config.id, "model")) is ModelAvailability.UNAVAILABLE
            adapter.online = True
            await runtime.refresh_backend(config.id)
            assert runtime.configuration.backend(config.id).models == ()
            assert runtime.configuration.backend(config.id).defaults.model_id is None
            assert harness.store.load().backends.backend(config.id).models == ()
        finally:
            assert await runtime.shutdown()

    asyncio.run(exercise())


def test_shutdown_finishes_deletion_and_persists_its_configuration(tmp_path: Path) -> None:
    async def exercise() -> None:
        config = backend()
        harness = Harness(tmp_path, (config,), adapter_factory=DeletionBackend)
        runtime = harness.runtime
        adapter = harness.adapters[config.id]
        assert isinstance(adapter, DeletionBackend)
        adapter.delete_release.clear()
        try:
            deletion = asyncio.create_task(runtime.delete_model(ModelRef(config.id, "model")))
            await adapter.delete_started.wait()
            stopping = asyncio.create_task(runtime.shutdown())
            await asyncio.sleep(0)
            assert not stopping.done()
            adapter.delete_release.set()
            await deletion
            assert await stopping
            assert harness.store.load().backends.backend(config.id).models == ()
            assert adapter.deleted == ["model"] and adapter.closed
        finally:
            adapter.delete_release.set()
            assert await runtime.shutdown()

    asyncio.run(exercise())


def test_deletion_blocks_new_work_until_state_is_saved_and_survives_caller_cancellation(tmp_path: Path) -> None:
    async def exercise() -> None:
        config = backend()
        harness = Harness(tmp_path, (config,), adapter_factory=DeletionBackend)
        runtime = harness.runtime
        adapter = harness.adapters[config.id]
        assert isinstance(adapter, DeletionBackend)
        adapter.delete_release.clear()
        try:
            chat = await harness.chat()
            deletion = asyncio.create_task(runtime.delete_model(ModelRef(config.id, "model")))
            await adapter.delete_started.wait()
            with pytest.raises(ChatBusy):
                await runtime.remove_backend(config.id)
            assert await runtime.generate(chat.id, chat.revision) is None
            assert not adapter.requests
            _ = deletion.cancel()
            await asyncio.sleep(0)
            assert not deletion.done()
            adapter.delete_release.set()
            with pytest.raises(asyncio.CancelledError):
                await deletion
            assert adapter.deleted == ["model"]
            assert runtime.configuration.backend(config.id).models == ()
        finally:
            adapter.delete_release.set()
            assert await runtime.shutdown()

    asyncio.run(exercise())


@pytest.mark.parametrize("queued", [False, True])
def test_deletion_rejects_active_and_queued_models(tmp_path: Path, queued: bool) -> None:
    async def exercise() -> None:
        config = backend()
        if queued:
            config = replace(config, models=(*config.models, RegisteredModel(ModelDescriptor("other", "Other"))))
        harness = Harness(tmp_path, (config,), adapter_factory=DeletionBackend)
        runtime = harness.runtime
        adapter = harness.adapters[config.id]
        assert isinstance(adapter, DeletionBackend)
        plan = Plan(hold=True)
        adapter.plans.append(plan)
        try:
            first = await harness.chat()
            running = await runtime.generate(first.id, first.revision)
            assert running is not None
            await plan.produced.wait()
            target = "model"
            if queued:
                second = await harness.chat()
                profile = second.inference.selected_profile
                assert profile is not None
                await runtime.set_profile(second.id, second.revision, replace(profile, model_id="other"))
                waiting = await runtime.generate(second.id, second.revision)
                assert waiting is not None
                target = "other"
            with pytest.raises(ChatBusy, match="queued or active"):
                await runtime.delete_model(ModelRef(config.id, target))
            assert not adapter.delete_started.is_set()
        finally:
            plan.release.set()
            assert await runtime.shutdown()

    asyncio.run(exercise())


@pytest.mark.parametrize("download_first", [False, True])
def test_deletion_and_downloads_cannot_overlap(tmp_path: Path, download_first: bool) -> None:
    async def exercise() -> None:
        config = backend()
        harness = Harness(tmp_path, (config,), adapter_factory=DeletionBackend)
        runtime = harness.runtime
        adapter = harness.adapters[config.id]
        assert isinstance(adapter, DeletionBackend)
        catalog = HuggingFaceModel("owner/model", (GGUFVariant("Q4_K_M", 100),))
        request = ModelDownloadRequest(catalog.repository, "Q4_K_M")
        try:
            with patch("jouzetsu.inference.inspect_huggingface_model", AsyncMock(return_value=catalog)):
                _ = await runtime.inspect_model_download(config.id, catalog.repository)
            if download_first:
                job = await runtime.start_model_download(config.id, request)
                await adapter.download_started.wait()
                with pytest.raises(ChatBusy, match="download to finish"):
                    await runtime.delete_model(ModelRef(config.id, "model"))
                assert not adapter.delete_started.is_set()
                await runtime.cancel_model_download(config.id, job.id)
                assert job.task is not None
                await job.task
            else:
                adapter.delete_release.clear()
                deletion = asyncio.create_task(runtime.delete_model(ModelRef(config.id, "model")))
                await adapter.delete_started.wait()
                with pytest.raises(ChatBusy, match="maintenance to finish"):
                    _ = await runtime.start_model_download(config.id, request)
                assert not adapter.download_started.is_set()
                adapter.delete_release.set()
                await deletion
        finally:
            adapter.delete_release.set()
            assert await runtime.shutdown()

    asyncio.run(exercise())


@pytest.mark.parametrize("disabled", [False, True])
def test_deletion_rejects_disabled_or_unsupported_backends(tmp_path: Path, disabled: bool) -> None:
    async def exercise() -> None:
        config = replace(backend(), enabled=not disabled)
        harness = Harness(tmp_path, (config,), adapter_factory=DeletionBackend if disabled else FakeBackend)
        try:
            with pytest.raises(ValueError, match="disabled" if disabled else "does not support"):
                await harness.runtime.delete_model(ModelRef(config.id, "model"))
            assert harness.runtime.configuration.backend(config.id) == config
        finally:
            assert await harness.runtime.shutdown()

    asyncio.run(exercise())


def test_delete_route_requires_csrf_current_snapshot_and_registered_model(tmp_path: Path) -> None:
    async def exercise() -> None:
        config = backend()
        harness = Harness(tmp_path, (config,))
        adapter = DeletionBackend(config)
        state = AppState(
            harness.persistence.config,
            harness.storage,
            config_store=harness.store,
            backend_factory=lambda _config: adapter,
        )
        application = WebApplication(state.config, state, on_startup=noop, on_shutdown=noop)
        path = f"/settings/backends/{config.id}/delete-model"
        try:
            async with httpx.AsyncClient(
                transport=transport(application, client_ip="127.0.0.1"), base_url="http://test"
            ) as client:
                page = await client.get("/chats")
                headers = {**csrf_headers(page), "HX-Request": "true"}
                values = {"backend_fingerprint": backend_fingerprint(config), "model_id": "model"}
                assert (await client.post(path, data=values)).status_code == 403
                stale = await client.post(path, data={**values, "backend_fingerprint": "old"}, headers=headers)
                assert stale.status_code == 409
                missing = await client.post(path, data={**values, "model_id": "unknown"}, headers=headers)
                assert missing.status_code == 400
                assert not adapter.delete_started.is_set()
                response = await client.post(path, data=values, headers=headers)
                assert response.status_code == 200
                assert "Model+deleted" in response.headers["X-Jouzetsu-Location"]
                fragment = await client.get("/fragments/backends")
                assert 'data-model-card="model"' not in fragment.text
                assert adapter.deleted == ["model"]
        finally:
            await close_web_application(application, state)
            assert await harness.runtime.shutdown()

    asyncio.run(exercise())
