"""Public repository selection, native transfers and server-owned download jobs."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from aiohttp import web
from app_support import WebHarness
from inference_support import FakeBackend, Harness, backend
from test_backends import server
from web_support import close_web_application, csrf_headers, noop, transport

from jouzetsu.backend_codec import backend_fingerprint
from jouzetsu.backend_models import BackendConfig, BackendKind, ModelRef
from jouzetsu.backend_protocol import BackendError, BackendErrorCategory, ModelDiscovery, ModelDownloads
from jouzetsu.backends import LMStudioBackend, create_backend
from jouzetsu.events import StateChangeKind
from jouzetsu.huggingface import parse_huggingface_model
from jouzetsu.inference import ChangeKind, ChatBusy, RevisionConflict
from jouzetsu.model_downloads import (
    DownloadPhase,
    DownloadProgress,
    GGUFVariant,
    HuggingFaceModel,
    ModelDownloadRequest,
    huggingface_repository,
)
from jouzetsu.ollama_backend import OllamaBackend
from jouzetsu.runtime import ModelDescriptor
from jouzetsu.state import AppState
from jouzetsu.web.application import WebApplication
from jouzetsu.web.ui_events import UiEventBroker

_CATALOG = HuggingFaceModel("owner/model-GGUF", (GGUFVariant("Q4_K_M", 100), GGUFVariant("Q8_0", 200)))
_REQUEST = ModelDownloadRequest(_CATALOG.repository, "Q4_K_M")


@pytest.mark.parametrize(
    "source", ["owner/model-GGUF", "https://huggingface.co/owner/model-GGUF/", "https://hf.co/owner/model-GGUF"]
)
def test_huggingface_repository_inputs(source: str) -> None:
    assert huggingface_repository(source) == _CATALOG.repository


@pytest.mark.parametrize(
    "source",
    [
        "https://example.com/owner/model",
        "http://huggingface.co/owner/model",
        "https://huggingface.co@localhost/owner/model",
        "https://huggingface.co/owner/model?x=1",
        "https://huggingface.co/owner/model#main",
        "owner/../model",
        "owner/model/tree/main",
        "owner/model:latest",
        "https://huggingface.co/owner/model/blob/main/model.gguf",
        "owner/model..gguf",
        "https://huggingface.co/own\ner/model",
        "https://hugging\tface.co/owner/model",
    ],
)
def test_huggingface_rejects_non_repository_urls(source: str) -> None:
    with pytest.raises(ValueError):
        _ = huggingface_repository(source)


def metadata(*files: tuple[str, int | None]) -> dict[str, object]:
    return {
        "private": False,
        "gated": False,
        "siblings": [{"rfilename": filename, "size": size} for filename, size in files],
    }


def test_repository_sizes_group_complete_shards_and_ignore_projectors() -> None:
    catalog = parse_huggingface_model(
        _CATALOG.repository,
        metadata(
            ("model-Q4_K_M-00001-of-00002.gguf", 40),
            ("model-Q4_K_M-00002-of-00002.gguf", 60),
            ("model-Q8_0.gguf", 200),
            ("mmproj-model-f16.gguf", 20),
            ("README.md", 10),
        ),
    )
    assert catalog == _CATALOG
    unknown = parse_huggingface_model(_CATALOG.repository, metadata(("model.Q4_K_M.gguf", None)))
    assert unknown.variants == (GGUFVariant("Q4_K_M"),)


@pytest.mark.parametrize("architecture", ["strata", "strata-ple", "STRATA-Q4-LITE", " strata-ple ", None])
def test_strata_packages_are_rejected_even_without_architecture_metadata(architecture: str | None) -> None:
    payload = metadata(
        ("strata/ple-Uncensored-AD-Q5_1.gguf", 15360344384),
        ("strata/trunk40-Uncensored-AD-IQ4_XS.gguf", 21714771264),
        ("vision/mmproj-Qwen4-35B-A3B-Uncensored-AD-BF16.gguf", 902822048),
    )
    if architecture is not None:
        payload["gguf"] = {"architecture": architecture}
    with pytest.raises(
        ValueError, match="Strata runtime package" if architecture else "No unambiguous standalone GGUF"
    ):
        _ = parse_huggingface_model("Jimesarrice/Qwen4-Strata", payload)


@pytest.mark.parametrize("architecture", [None, "llama", "qwen4exp", "future-model-architecture"])
def test_repository_checks_do_not_require_an_architecture_allowlist(architecture: str | None) -> None:
    payload = metadata(("model-Q4_K_M.gguf", 100))
    payload["gguf"] = {"architecture": architecture}
    assert parse_huggingface_model(_CATALOG.repository, payload).variants == (GGUFVariant("Q4_K_M", 100),)


@pytest.mark.parametrize("architecture", ["", " ", 17, [], {}])
def test_invalid_gguf_architecture_metadata_fails_explicitly(architecture: object) -> None:
    payload = metadata(("model-Q4_K_M.gguf", 100))
    payload["gguf"] = {"architecture": architecture}
    with pytest.raises(BackendError, match="invalid GGUF architecture"):
        _ = parse_huggingface_model(_CATALOG.repository, payload)


@pytest.mark.parametrize("gguf", [False, "strata-ple", [], {1: "strata-ple"}])
def test_invalid_gguf_metadata_has_a_repository_specific_error(gguf: object) -> None:
    payload = metadata(("model-Q4_K_M.gguf", 100))
    payload["gguf"] = gguf
    with pytest.raises(BackendError, match="Hugging Face returned invalid GGUF metadata"):
        _ = parse_huggingface_model(_CATALOG.repository, payload)


@pytest.mark.parametrize(
    "companion",
    [
        "adapter-model-F16",
        "LoRA-model-F16",
        "model-LoRA-F16",
        "model-adapter-F16",
        "ple-model-F16",
        "trunk40-model-F16",
        "adapters/model-F16",
        "model-LoRA-F16-imat",
    ],
)
@pytest.mark.parametrize("split", [False, True])
def test_companion_files_are_not_offered_or_selected_by_shared_quantization(companion: str, split: bool) -> None:
    suffixes = ("-00001-of-00002", "-00002-of-00002") if split else ("",)
    companions = tuple((f"{companion}{suffix}.gguf", 20) for suffix in suffixes)
    payload = metadata(("model-Q4_K_M.gguf", 100), ("model-F16.gguf", 200), *companions)
    assert parse_huggingface_model(_CATALOG.repository, payload).variants == (GGUFVariant("Q4_K_M", 100),)
    with pytest.raises(ValueError, match="cannot be used alone"):
        _ = parse_huggingface_model(_CATALOG.repository, metadata(*companions))


@pytest.mark.parametrize(
    "model", ["model-LoRA-merged", "LoRA-merged-model", "merged-LoRA-model", "adapter-merged-model"]
)
def test_merged_lora_models_and_similarly_named_models_are_still_offered(model: str) -> None:
    catalog = parse_huggingface_model(
        _CATALOG.repository,
        metadata((f"{model}-Q4_K_M.gguf", 100), ("pleased-model-Q8_0.gguf", 200)),
    )
    assert catalog == _CATALOG


def test_dynamic_quantizations_retain_their_distinct_backend_tags() -> None:
    catalog = parse_huggingface_model(
        _CATALOG.repository,
        metadata(
            ("model-Q4_K_XL.gguf", 100),
            ("model-UD-Q4_K_XL.gguf", 110),
            ("model-UD-IQ3_XXS.gguf", 80),
        ),
    )
    assert {v.quantization for v in catalog.variants} == {"Q4_K_XL", "UD-Q4_K_XL", "UD-IQ3_XXS"}
    request = ModelDownloadRequest(catalog.repository, "UD-Q4_K_XL")
    assert request.ollama_model.endswith(":UD-Q4_K_XL")


@pytest.mark.parametrize(
    "model",
    ["CaptainErisNebula-12B-Chimera-v1.1", "CaptainErisNebula-12B-AOE-v1", "Irix-12B-Reasoner-v.0.2"],
)
@pytest.mark.parametrize("split", [False, True])
def test_repository_retains_imatrix_suffix_in_ollama_tag(model: str, split: bool) -> None:
    files = (
        (
            (f"Q4_K_M/{model}-Q4_K_M-imat-00001-of-00002.gguf", 40),
            (f"Q4_K_M/{model}-Q4_K_M-imat-00002-of-00002.gguf", 60),
        )
        if split
        else ((f"{model}-Q4_K_M-imat.gguf", 100),)
    )
    catalog = parse_huggingface_model(f"Lewdiculous/{model}-GGUF-IQ-Imatrix", metadata(*files))
    assert catalog.variants == (GGUFVariant("Q4_K_M", 100, "Q4_K_M-imat"),)


@pytest.mark.parametrize("tag", ["", "Q4_K_M/other", "Q4_K_M:other", "Q4_K_M\n", "https://example.com", "Q" * 81])
def test_download_tags_reject_invalid_registry_syntax(tag: str) -> None:
    with pytest.raises(ValueError, match="Ollama download tag"):
        _ = GGUFVariant("Q4_K_M", ollama_tag=tag)
    with pytest.raises(ValueError, match="Ollama download tag"):
        _ = replace(_REQUEST, ollama_tag=tag)


def test_download_tags_accept_ollama_length_and_character_boundaries() -> None:
    tag = "_" + "a" * 79
    request = replace(_REQUEST, ollama_tag=tag)
    assert request.ollama_model.endswith(f":{tag}")
    with pytest.raises(ValueError, match="Ollama download tag"):
        _ = replace(_REQUEST, quantization="Q4_" + "A" * 78).ollama_model


def test_catalog_rejects_mutable_variant_collections() -> None:
    with pytest.raises(TypeError, match="immutable tuple"):
        _ = HuggingFaceModel(_CATALOG.repository, list(_CATALOG.variants))  # type: ignore[arg-type]


@pytest.mark.parametrize("quantization", ["TQ1_0", "TQ2_0", "F8_E4M3", "MXFP4_MOE"])
def test_repository_recognises_ternary_and_float_quantizations(quantization: str) -> None:
    catalog = parse_huggingface_model(_CATALOG.repository, metadata((f"model-{quantization}.gguf", 100)))
    assert catalog.variants == (GGUFVariant(quantization, 100),)


@pytest.mark.parametrize(
    "payload",
    [
        {"private": True, "gated": False, "siblings": []},
        {"private": False, "gated": "auto", "siblings": []},
        metadata(("model.safetensors", 100)),
        metadata(("model-Q4_K_M-00001-of-00002.gguf", 40)),
        metadata(("model-Q4_K_M-00000-of-00001.gguf", 40)),
        metadata(("model-Q4_K_M.gguf", 100), ("other-Q4_K_M.gguf", 100)),
    ],
)
def test_unsupported_repositories_fail_explicitly(payload: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        _ = parse_huggingface_model(_CATALOG.repository, payload)


@pytest.mark.parametrize("kind", [BackendKind.LM_STUDIO, BackendKind.OLLAMA])
@pytest.mark.parametrize("ollama_tag", [None, "Q4_K_M-imat"])
def test_native_downloads_use_backend_storage_and_report_completion(kind: BackendKind, ollama_tag: str | None) -> None:
    async def exercise() -> None:
        calls: list[tuple[str, object]] = []
        request = replace(_REQUEST, ollama_tag=ollama_tag)

        async def handler(req: web.Request) -> web.Response:
            calls.append((req.path, await req.json() if req.method == "POST" else None))
            if req.path.endswith("/api/pull"):
                return web.Response(
                    text="\n".join(
                        json.dumps(item)
                        for item in (
                            {"status": "pulling manifest"},
                            {"status": "pulling sha256:a", "digest": "sha256:a", "total": 100, "completed": 100},
                            {"status": "pulling sha256:b", "digest": "sha256:b", "total": 10, "completed": 5},
                            {"status": "verifying sha256 digest"},
                            {"status": "success"},
                        )
                    )
                    + "\n"
                )
            if req.path.endswith("/download"):
                return web.json_response({"job_id": "job_1", "status": "downloading", "total_size_bytes": 100})
            return web.json_response(
                {
                    "job_id": "job_1",
                    "status": "completed",
                    "total_size_bytes": 100,
                    "downloaded_bytes": 100,
                }
            )

        async with server(handler) as url:
            adapter = create_backend(BackendConfig.create(kind, "Downloads", url))
            provider = adapter.model_downloads
            assert provider is not None
            try:
                with patch("jouzetsu.backends._DOWNLOAD_POLL_SECONDS", 0):
                    events = [event async for event in provider.download_model(request)]
                assert events[-1].phase is DownloadPhase.COMPLETED
                if kind is BackendKind.LM_STUDIO:
                    assert calls[0] == ("/api/v1/models/download", {"model": request.url, "quantization": "Q4_K_M"})
                    assert calls[1][0] == "/api/v1/models/download/status/job_1"
                    assert events[-1].downloaded_bytes == 100
                    assert not provider.supports_download_cancellation
                else:
                    expected_tag = ollama_tag or "Q4_K_M"
                    assert calls == [
                        ("/v1/api/pull", {"model": f"hf.co/{request.repository}:{expected_tag}", "stream": True})
                    ]
                    assert events[2].downloaded_bytes == 105
                    assert events[2].total_bytes == 110
                    assert events[-1].downloaded_bytes == events[-1].total_bytes == 110
                    assert provider.supports_download_cancellation
            finally:
                await adapter.close()

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "cleanup",
    [
        "removing any unused layers",
        "removing unused layers",
        "couldn't remove unused layers: PRIVATE_BACKEND_PATH",
    ],
)
def test_ollama_accepts_cleanup_statuses_without_exposing_them(cleanup: str) -> None:
    async def exercise() -> None:
        async def handler(_: web.Request) -> web.Response:
            return web.Response(
                text="\n".join(
                    json.dumps(event)
                    for event in (
                        {"status": "pulling layer", "digest": "layer", "total": 100, "completed": 50},
                        {"status": "pulling layer", "digest": "layer", "completed": 75},
                        {"status": cleanup},
                        {"status": "success"},
                    )
                )
                + "\n"
            )

        async with server(handler) as url:
            adapter = OllamaBackend(BackendConfig.create(BackendKind.OLLAMA, "Downloads", url))
            try:
                events = [event async for event in adapter.download_model(_REQUEST)]
                assert events[1].downloaded_bytes == 75 and events[1].total_bytes == 100
                assert events[-1] == DownloadProgress(DownloadPhase.COMPLETED, 100, 100)
            finally:
                await adapter.close()

    asyncio.run(exercise())


@pytest.mark.parametrize("failure", ["error", "disconnect", "invalid_bytes", "invalid_status", "http"])
def test_ollama_download_failures_never_confirm_success_or_expose_response_bodies(failure: str) -> None:
    async def exercise() -> None:
        async def handler(_: web.Request) -> web.Response:
            match failure:
                case "error":
                    payload = {"error": "SECRET"}
                case "disconnect":
                    payload = {"status": "pulling manifest"}
                case "invalid_bytes":
                    payload = {"status": "pulling x", "digest": "x", "total": 1, "completed": 2}
                case _:
                    payload = {"status": "SECRET"}
            return web.Response(text=json.dumps(payload) + "\n", status=500 if failure == "http" else 200)

        async with server(handler) as url:
            adapter = OllamaBackend(BackendConfig.create(BackendKind.OLLAMA, "Downloads", url))
            try:
                with pytest.raises(BackendError) as error:
                    _ = [event async for event in adapter.download_model(_REQUEST)]
                assert "SECRET" not in str(error.value)
            finally:
                await adapter.close()

    asyncio.run(exercise())


@pytest.mark.parametrize("status", ["already_downloaded", "failed", "unknown", "wrong_job", "invalid_bytes"])
def test_lmstudio_download_status_validation(status: str) -> None:
    async def exercise() -> None:
        calls = 0

        async def handler(_: web.Request) -> web.Response:
            nonlocal calls
            calls += 1
            if status == "wrong_job":
                return web.json_response({"status": "downloading", "job_id": f"job_{calls}"})
            if status == "invalid_bytes":
                return web.json_response({"status": "completed", "downloaded_bytes": True})
            return web.json_response({"status": status, "error": "SECRET"})

        async with server(handler) as url:
            adapter = LMStudioBackend(BackendConfig.create(BackendKind.LM_STUDIO, "Downloads", url))
            try:
                with patch("jouzetsu.backends._DOWNLOAD_POLL_SECONDS", 0):
                    if status == "already_downloaded":
                        events = [event async for event in adapter.download_model(_REQUEST)]
                        assert events == [DownloadProgress(DownloadPhase.COMPLETED)]
                        assert calls == 1
                    else:
                        with pytest.raises(BackendError) as error:
                            _ = [event async for event in adapter.download_model(_REQUEST)]
                        assert "SECRET" not in str(error.value)
            finally:
                await adapter.close()

    asyncio.run(exercise())


@pytest.mark.parametrize("job_id", [None, "", " job_1", ".", "..", 17])
def test_lmstudio_requires_a_valid_job_id_even_for_immediate_completion(job_id: object) -> None:
    async def exercise() -> None:
        async def handler(_: web.Request) -> web.Response:
            return web.json_response({"status": "completed", "job_id": job_id})

        async with server(handler) as url:
            adapter = LMStudioBackend(BackendConfig.create(BackendKind.LM_STUDIO, "Downloads", url))
            try:
                with pytest.raises(BackendError, match="job ID"):
                    _ = [event async for event in adapter.download_model(_REQUEST)]
            finally:
                await adapter.close()

    asyncio.run(exercise())


@pytest.mark.parametrize("status", ["failed", "completed"])
def test_lmstudio_checks_job_identity_for_every_polled_status(status: str) -> None:
    async def exercise() -> None:
        async def handler(req: web.Request) -> web.Response:
            return web.json_response(
                {
                    "status": "downloading" if req.method == "POST" else status,
                    "job_id": "correct" if req.method == "POST" else "wrong",
                }
            )

        async with server(handler) as url:
            adapter = LMStudioBackend(BackendConfig.create(BackendKind.LM_STUDIO, "Downloads", url))
            try:
                with patch("jouzetsu.backends._DOWNLOAD_POLL_SECONDS", 0):
                    with pytest.raises(BackendError, match="different download") as error:
                        _ = [event async for event in adapter.download_model(_REQUEST)]
                    assert error.value.category is BackendErrorCategory.PROTOCOL
            finally:
                await adapter.close()

    asyncio.run(exercise())


class DownloadBackend(FakeBackend):
    def __init__(self, config: BackendConfig) -> None:
        super().__init__(config)
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.downloads: list[ModelDownloadRequest] = []
        self.downloaded = False
        self.download_error: BackendError | None = None
        self.cancellable = True

    @property
    def model_downloads(self) -> ModelDownloads | None:
        return self if self.native else None

    @property
    def supports_download_cancellation(self) -> bool:
        return self.cancellable

    async def download_model(self, request: ModelDownloadRequest) -> AsyncGenerator[DownloadProgress]:
        self.downloads.append(request)
        self.entered.set()
        yield DownloadProgress(DownloadPhase.DOWNLOADING, 10, 100)
        await self.release.wait()
        if self.download_error is not None:
            raise self.download_error
        self.downloaded = True
        yield DownloadProgress(DownloadPhase.COMPLETED, 100, 100)

    async def discover_models(self) -> ModelDiscovery:
        original = await super().discover_models()
        return ModelDiscovery(
            True, original.models + ((ModelDescriptor("downloaded", "Downloaded"),) if self.downloaded else ())
        )


@pytest.mark.parametrize("latest_fails", [False, True])
def test_overlapping_repository_checks_cannot_publish_an_older_catalog(tmp_path: Path, latest_fails: bool) -> None:
    async def exercise() -> None:
        config = backend(native=True)
        harness = Harness(tmp_path, (config,), adapter_factory=DownloadBackend)
        runtime = harness.runtime
        entered = asyncio.Event()
        release = asyncio.Event()
        newest = replace(_CATALOG, repository="owner/new-model")

        async def inspect(source: str) -> HuggingFaceModel:
            if source == _CATALOG.repository:
                entered.set()
                await release.wait()
                return _CATALOG
            if latest_fails:
                raise ValueError("No standalone model")
            return newest

        with patch("jouzetsu.inference.inspect_huggingface_model", inspect):
            older = asyncio.create_task(runtime.inspect_model_download(config.id, _CATALOG.repository))
            try:
                await asyncio.wait_for(entered.wait(), 1)
                if latest_fails:
                    with pytest.raises(ValueError, match="No standalone model"):
                        _ = await runtime.inspect_model_download(config.id, newest.repository)
                else:
                    assert await runtime.inspect_model_download(config.id, newest.repository) is newest
                release.set()
                with pytest.raises(RevisionConflict, match="newer repository check"):
                    _ = await older
                assert runtime.download_catalog(config.id) is (None if latest_fails else newest)
                assert [change.kind for change in harness.changes] == [ChangeKind.BACKENDS]
            finally:
                release.set()
                _ = await asyncio.gather(older, return_exceptions=True)
                assert await runtime.shutdown()

    asyncio.run(exercise())


@pytest.mark.parametrize("ollama_tag", [None, "Q4_K_M-imat"])
def test_background_download_deduplicates_and_allows_chat_and_refreshes_inventory(
    tmp_path: Path, ollama_tag: str | None
) -> None:
    async def exercise() -> None:
        config = backend(native=True)
        harness = Harness(tmp_path, (config,), adapter_factory=DownloadBackend)
        runtime = harness.runtime
        adapter = harness.adapters[config.id]
        assert isinstance(adapter, DownloadBackend)
        catalog = replace(
            _CATALOG, variants=(replace(_CATALOG.variants[0], ollama_tag=ollama_tag), _CATALOG.variants[1])
        )
        try:
            with patch("jouzetsu.inference.inspect_huggingface_model", AsyncMock(return_value=catalog)):
                _ = await runtime.inspect_model_download(config.id, _CATALOG.repository)
            job = await runtime.start_model_download(config.id, _REQUEST)
            await adapter.entered.wait()
            assert job.progress.downloaded_bytes == 10
            assert await runtime.start_model_download(config.id, _REQUEST) is job
            assert adapter.downloads == [replace(_REQUEST, ollama_tag=ollama_tag)]
            with pytest.raises(ChatBusy, match="active model download"):
                _ = await runtime.start_model_download(config.id, replace(_REQUEST, quantization="Q8_0"))
            with pytest.raises(ChatBusy):
                await runtime.remove_backend(config.id)
            with pytest.raises(ChatBusy):
                await runtime.update_backend(replace(config, base_url="http://localhost:9999/v1"))
            chat = await harness.chat()
            generation = await runtime.generate(chat.id, chat.revision)
            assert generation is not None and generation.task is not None
            await generation.task
            assert adapter.requests
            assert job.active
            adapter.release.set()
            assert job.task is not None
            await job.task
            assert job.progress.phase is DownloadPhase.COMPLETED
            assert runtime.model_availability(ModelRef(config.id, "downloaded")).value == "available"
            assert runtime.configuration.backend(config.id).model("downloaded")
        finally:
            assert await runtime.shutdown()

    asyncio.run(exercise())


@pytest.mark.parametrize("cancel_immediately", [True, False])
def test_download_cancellation_releases_backend_even_before_task_start(
    tmp_path: Path, cancel_immediately: bool
) -> None:
    async def exercise() -> None:
        config = backend(native=True)
        harness = Harness(tmp_path, (config,), adapter_factory=DownloadBackend)
        runtime = harness.runtime
        adapter = harness.adapters[config.id]
        assert isinstance(adapter, DownloadBackend)
        with patch("jouzetsu.inference.inspect_huggingface_model", AsyncMock(return_value=_CATALOG)):
            _ = await runtime.inspect_model_download(config.id, _CATALOG.repository)
        job = await runtime.start_model_download(config.id, _REQUEST)
        if not cancel_immediately:
            await adapter.entered.wait()
        with pytest.raises(RevisionConflict):
            await runtime.cancel_model_download(config.id, "stale-job")
        await runtime.cancel_model_download(config.id, job.id)
        assert job.task is not None
        await job.task
        assert job.progress.phase is DownloadPhase.CANCELLED
        await runtime.set_default_backend(None)
        await runtime.remove_backend(config.id)
        assert adapter.closed
        assert await runtime.shutdown()

    asyncio.run(exercise())


def test_download_errors_remain_visible_and_retry_is_possible(tmp_path: Path) -> None:
    async def exercise() -> None:
        config = backend(native=True)
        harness = Harness(tmp_path, (config,), adapter_factory=DownloadBackend)
        runtime = harness.runtime
        adapter = harness.adapters[config.id]
        assert isinstance(adapter, DownloadBackend)
        adapter.download_error = BackendError(BackendErrorCategory.DOWNLOAD_FAILURE, "No disk space.")
        adapter.release.set()
        with patch("jouzetsu.inference.inspect_huggingface_model", AsyncMock(return_value=_CATALOG)):
            _ = await runtime.inspect_model_download(config.id, _CATALOG.repository)
        job = await runtime.start_model_download(config.id, _REQUEST)
        assert job.task is not None
        await job.task
        assert job.progress.phase is DownloadPhase.FAILED
        assert job.error == "No disk space."
        adapter.download_error = None
        retry = await runtime.start_model_download(config.id, _REQUEST)
        assert retry.id != job.id and retry.task is not None
        await retry.task
        assert retry.progress.phase is DownloadPhase.COMPLETED
        assert await runtime.shutdown()

    asyncio.run(exercise())


def test_shutdown_stops_tracking_without_waiting_for_model_download(tmp_path: Path) -> None:
    async def exercise() -> None:
        config = backend(native=True)
        harness = Harness(tmp_path, (config,), adapter_factory=DownloadBackend)
        runtime = harness.runtime
        adapter = harness.adapters[config.id]
        assert isinstance(adapter, DownloadBackend)
        adapter.cancellable = False
        with patch("jouzetsu.inference.inspect_huggingface_model", AsyncMock(return_value=_CATALOG)):
            _ = await runtime.inspect_model_download(config.id, _CATALOG.repository)
        job = await runtime.start_model_download(config.id, _REQUEST)
        await adapter.entered.wait()
        with pytest.raises(ValueError, match="does not support cancelling"):
            await runtime.cancel_model_download(config.id, job.id)
        assert await runtime.shutdown()
        assert not job.active and adapter.closed
        assert "may continue" in job.error

    asyncio.run(exercise())


@pytest.mark.parametrize("update_seconds", [0.0, 1_000_000.0])
def test_progress_notifications_skip_unchanged_polls_and_publish_phase_changes(
    tmp_path: Path,
    update_seconds: float,
) -> None:
    class RepeatingBackend(DownloadBackend):
        async def download_model(self, request: ModelDownloadRequest) -> AsyncGenerator[DownloadProgress]:
            for _ in range(100):
                yield DownloadProgress(DownloadPhase.DOWNLOADING, 10, 100)
            yield DownloadProgress(DownloadPhase.PAUSED, 10, 100)
            self.entered.set()
            await self.release.wait()
            yield DownloadProgress(DownloadPhase.COMPLETED, 100, 100)

    async def exercise() -> None:
        config = backend(native=True)
        harness = Harness(tmp_path, (config,), adapter_factory=RepeatingBackend)
        runtime = harness.runtime
        adapter = harness.adapters[config.id]
        assert isinstance(adapter, RepeatingBackend)
        try:
            with patch("jouzetsu.inference.inspect_huggingface_model", AsyncMock(return_value=_CATALOG)):
                _ = await runtime.inspect_model_download(config.id, _CATALOG.repository)
            with patch("jouzetsu.inference._DOWNLOAD_UPDATE_SECONDS", update_seconds):
                job = await runtime.start_model_download(config.id, _REQUEST)
                harness.changes.clear()
                await adapter.entered.wait()
                assert [change.kind for change in harness.changes] == [ChangeKind.BACKENDS, ChangeKind.BACKENDS]
                assert job.progress.phase is DownloadPhase.PAUSED
        finally:
            assert await runtime.shutdown()

    asyncio.run(exercise())


@pytest.mark.parametrize("other", list(StateChangeKind))
def test_backend_updates_survive_coalescing_without_losing_chat_changes(tmp_path: Path, other: StateChangeKind) -> None:
    async def exercise() -> None:
        harness = WebHarness(tmp_path)
        broker: UiEventBroker = harness.web._event_broker  # pyright: ignore[reportPrivateUsage]
        queue = broker.subscribe()
        try:
            for kind in (StateChangeKind.BACKENDS, other, StateChangeKind.BACKENDS):
                await broker._on_state_change(kind)  # pyright: ignore[reportPrivateUsage]
            event = queue.get_nowait()
            assert event.backends_changed
            if other in {StateChangeKind.FULL, StateChangeKind.CONFIG}:
                assert event.kind is StateChangeKind.FULL
            elif other not in {StateChangeKind.CHARACTERS, StateChangeKind.BACKENDS}:
                assert event.kind is other
            assert event.characters_changed is (other is StateChangeKind.CHARACTERS)
            assert event.configuration_changed is (other is StateChangeKind.CONFIG)
        finally:
            await harness.close()

    asyncio.run(exercise())


def test_download_routes_require_checked_quantization_snapshot_and_csrf(tmp_path: Path) -> None:
    async def exercise() -> None:
        config = backend(native=True)
        harness = Harness(tmp_path, (config,), adapter_factory=DownloadBackend)
        state = AppState(
            harness.persistence.config,
            harness.storage,
            config_store=harness.store,
            backend_factory=DownloadBackend,
        )
        application = WebApplication(state.config, state, on_startup=noop, on_shutdown=noop)
        prefix = f"/settings/backends/{config.id}"
        try:
            async with httpx.AsyncClient(
                transport=transport(application, client_ip="127.0.0.1"), base_url="http://test"
            ) as client:
                page = await client.get("/chats")
                headers = {**csrf_headers(page), "HX-Request": "true"}
                values = {"backend_fingerprint": backend_fingerprint(config), "repository": _CATALOG.repository}
                assert (await client.post(f"{prefix}/inspect-download", data=values)).status_code == 403
                with patch("jouzetsu.inference.inspect_huggingface_model", AsyncMock(return_value=_CATALOG)):
                    response = await client.post(f"{prefix}/inspect-download", data=values, headers=headers)
                assert response.status_code == 200
                fragment = await client.get("/fragments/backends")
                assert "Q4_K_M · 100 B" in fragment.text
                assert f'href="{_REQUEST.url}"' in fragment.text
                assert "File checks do not confirm runtime compatibility" in fragment.text
                missing_catalog = await client.post(
                    f"{prefix}/download-model", data={**values, "quantization": "Q4_K_M"}, headers=headers
                )
                assert missing_catalog.status_code == 400
                catalog_id = state.inference.download_catalog_id(config.id)
                assert catalog_id is not None
                values["catalog_id"] = catalog_id
                with patch(
                    "jouzetsu.inference.inspect_huggingface_model",
                    AsyncMock(side_effect=ValueError("This repository contains a Strata runtime package.")),
                ):
                    rejected = await client.post(f"{prefix}/inspect-download", data=values, headers=headers)
                assert rejected.status_code == 400
                assert "Strata runtime package" in rejected.text
                assert state.inference.download_catalog(config.id) is None
                fragment = await client.get("/fragments/backends")
                assert 'name="quantization"' not in fragment.text
                assert (
                    await client.post(
                        f"{prefix}/download-model", data={**values, "quantization": "Q4_K_M"}, headers=headers
                    )
                ).status_code == 400
                assert state.inference.model_download(config.id) is None
                with patch("jouzetsu.inference.inspect_huggingface_model", AsyncMock(return_value=_CATALOG)):
                    assert (
                        await client.post(f"{prefix}/inspect-download", data=values, headers=headers)
                    ).status_code == 200
                stale_catalog = await client.post(
                    f"{prefix}/download-model", data={**values, "quantization": "Q4_K_M"}, headers=headers
                )
                assert stale_catalog.status_code == 409
                assert "repository check has changed" in stale_catalog.text
                assert state.inference.model_download(config.id) is None
                catalog_id = state.inference.download_catalog_id(config.id)
                assert catalog_id is not None
                values["catalog_id"] = catalog_id
                assert (
                    await client.post(
                        f"{prefix}/download-model", data={**values, "quantization": "Q2_K"}, headers=headers
                    )
                ).status_code == 400
                stale = await client.post(
                    f"{prefix}/download-model",
                    data={**values, "quantization": "Q4_K_M", "backend_fingerprint": "old"},
                    headers=headers,
                )
                assert stale.status_code == 409
                response = await client.post(
                    f"{prefix}/download-model", data={**values, "quantization": "Q4_K_M"}, headers=headers
                )
                assert response.status_code == 200
                job = state.inference.model_download(config.id)
                assert job is not None and job.active
                response = await client.post(
                    f"{prefix}/cancel-download", data={"download_job_id": job.id}, headers=headers
                )
                assert response.status_code == 200
                assert job.task is not None
                await job.task
                fragment = await client.get("/fragments/backends")
                assert 'data-download-phase="cancelled"' in fragment.text
        finally:
            await close_web_application(application, state)
            assert await harness.runtime.shutdown()

    asyncio.run(exercise())
