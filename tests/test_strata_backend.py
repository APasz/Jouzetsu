"""Strata's native identity and lifecycle contract, with the real HTTP transport."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
from aiohttp import web
from image_support import image_bytes
from test_backends import request, server

from jouzetsu.backend_codec import decode_backends, encode_backends
from jouzetsu.backend_http import HttpTransport
from jouzetsu.backend_models import BackendConfig, BackendConfiguration, BackendKind, ModelRef
from jouzetsu.backend_protocol import BackendError, BackendErrorCategory, InferenceMessage
from jouzetsu.backends import create_backend
from jouzetsu.image_storage import ImageStorage
from jouzetsu.inference_backends import BackendRuntime
from jouzetsu.runtime import ModelLoadProgress, ModelReady, PredictionComplete, PredictionFragment
from jouzetsu.strata_backend import StrataBackend

MODEL = "catalog-model"


def health(*, loaded: bool = True) -> dict[str, object]:
    return {
        "service": "strata",
        "model": MODEL,
        "loaded": loaded,
        "images": True,
        "max_context": 32768,
        "family": "qwen4",
    }


def inventory(*, loaded: bool = True) -> dict[str, object]:
    return {
        "data": [
            {"id": MODEL, "status": {"value": "loaded" if loaded else "unloaded"}},
            {"id": "alias", "alias_of": MODEL},
            {"id": "image-generator", "architecture": {"output_modalities": ["image"]}},
        ]
    }


def test_strata_configuration_and_auth_reference_round_trip() -> None:
    config = replace(
        BackendConfig.create(BackendKind.STRATA, "Strata", "http://localhost:8080/v1"), api_key_env="TEST_KEY"
    )
    configuration = BackendConfiguration((config,), config.id)
    assert decode_backends(encode_backends(configuration)) == configuration
    assert config.kind.supports_model_management and config.kind.supports_reasoning_controls
    assert config.model_management is not None
    for name in ("", "raw key", "SECRET\n", "0KEY", "API-KEY"):
        with pytest.raises(ValueError, match="variable name"):
            _ = replace(config, api_key_env=name)
    with pytest.raises(ValueError, match="/v1"):
        _ = replace(config, base_url="http://localhost:8080")
    encoded = encode_backends(configuration)
    del cast(list[dict[str, object]], encoded["backends"])[0]["api_key_env"]
    assert decode_backends(encoded).backend(config.id).api_key_env is None


def test_strata_discovers_canonical_model_and_confirms_lifecycle() -> None:
    async def exercise() -> None:
        loaded = False
        mutations: list[str] = []

        async def handler(req: web.Request) -> web.Response:
            nonlocal loaded
            if req.path.endswith("/health"):
                return web.json_response(health(loaded=loaded))
            if req.path.endswith("/models"):
                return web.json_response(inventory(loaded=loaded))
            assert await req.json() == {"model": MODEL}
            mutations.append(req.path)
            loaded = req.path.endswith("/load")
            return web.json_response({**health(loaded=loaded), "status": "loaded" if loaded else "unloaded"})

        async with server(handler) as url:
            adapter = create_backend(BackendConfig.create(BackendKind.STRATA, "Strata", url + "/proxy/v1"))
            try:
                assert adapter.model_downloads is None
                assert adapter.model_deletion is None
                discovered = await adapter.discover_models()
                assert len(discovered.models) == 1
                model = discovered.models[0]
                assert model.key == MODEL and not model.is_loaded
                assert model.context_length == 32768
                assert model.capabilities.vision is True
                assert model.capabilities.reasoning_options == ("off", "low", "high", "max")
                assert model.capabilities.reasoning_default is None
                management = adapter.model_management
                assert management is not None
                events = [event async for event in management.load_model(MODEL)]
                assert isinstance(events[0], ModelLoadProgress)
                assert events[-1] == ModelReady(MODEL, MODEL, 32768, MODEL)
                assert len([event async for event in management.load_model(MODEL)]) == 1
                await management.unload_model(MODEL)
                await management.unload_model(MODEL)
                assert mutations == ["/v1/proxy/v1/load", "/v1/proxy/v1/unload", "/v1/proxy/v1/unload"]
            finally:
                await adapter.close()

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "field,value",
    [("service", "other"), ("model", " wrong "), ("loaded", 1), ("images", None), ("family", {}), ("max_context", 0)],
)
def test_strata_rejects_invalid_health(field: str, value: object) -> None:
    async def exercise() -> None:
        async def handler(_: web.Request) -> web.Response:
            return web.json_response({**health(), field: value})

        async with server(handler) as url:
            adapter = StrataBackend(BackendConfig.create(BackendKind.STRATA, "Strata", url))
            try:
                with pytest.raises(BackendError) as error:
                    _ = await adapter.discover_models()
                assert error.value.category is BackendErrorCategory.PROTOCOL
            finally:
                await adapter.close()

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "data",
    [
        None,
        [],
        [{"id": "different-model"}],
        [{"id": MODEL, "status": {"value": {}}}],
        [{"id": MODEL, "status": {"value": "unloaded"}}],
        [{"id": MODEL, "alias_of": "different-model"}],
        [{"id": MODEL}, {"id": MODEL}],
        [{"id": MODEL, "status": {"value": "loaded"}}, {"alias_of": MODEL}],
    ],
)
def test_strata_rejects_ambiguous_or_inconsistent_inventory(data: object) -> None:
    async def exercise() -> None:
        async def handler(req: web.Request) -> web.Response:
            return web.json_response(health() if req.path.endswith("/health") else {"data": data})

        async with server(handler) as url:
            adapter = StrataBackend(BackendConfig.create(BackendKind.STRATA, "Strata", url))
            try:
                with pytest.raises(BackendError) as error:
                    _ = await adapter.discover_models()
                assert error.value.category is BackendErrorCategory.PROTOCOL
            finally:
                await adapter.close()

    asyncio.run(exercise())


def test_unknown_strata_family_retains_unknown_reasoning_support() -> None:
    async def exercise() -> None:
        async def handler(req: web.Request) -> web.Response:
            return web.json_response(
                {**health(), "family": "future-family"} if req.path.endswith("/health") else inventory()
            )

        async with server(handler) as url:
            adapter = StrataBackend(BackendConfig.create(BackendKind.STRATA, "Strata", url))
            try:
                model = (await adapter.discover_models()).models[0]
                assert model.capabilities.vision is True
                assert model.capabilities.reasoning is None
                assert not model.capabilities.reasoning_options
            finally:
                await adapter.close()

    asyncio.run(exercise())


@pytest.mark.parametrize("other_models", [False, True])
def test_strata_restarts_a_crashed_engine_omitted_from_the_inventory(other_models: bool) -> None:
    async def exercise() -> None:
        loaded = False
        loads = 0

        async def handler(req: web.Request) -> web.Response:
            nonlocal loaded, loads
            if req.path.endswith("/health"):
                return web.json_response(health(loaded=loaded))
            if req.path.endswith("/models"):
                remaining = cast(list[object], inventory()["data"])[1:] if other_models else []
                return web.json_response(inventory() if loaded else {"data": remaining})
            assert req.path.endswith("/load") and await req.json() == {"model": MODEL}
            loads += 1
            loaded = True
            return web.json_response({**health(), "status": "loaded"})

        async with server(handler) as url:
            adapter = StrataBackend(BackendConfig.create(BackendKind.STRATA, "Strata", url))
            try:
                model = (await adapter.discover_models()).models[0]
                assert model.key == MODEL and not model.is_loaded
                events = [event async for event in adapter.load_model(MODEL)]
                assert events[-1] == ModelReady(MODEL, MODEL, 32768, MODEL)
                assert loads == 1
            finally:
                await adapter.close()

    asyncio.run(exercise())


def test_strata_unload_reaches_server_when_only_the_vision_encoder_remains() -> None:
    async def exercise() -> None:
        unloads = 0

        async def handler(req: web.Request) -> web.Response:
            nonlocal unloads
            if req.path.endswith("/health"):
                return web.json_response(health(loaded=False))
            if req.path.endswith("/models"):
                return web.json_response({"data": []})
            assert req.path.endswith("/unload") and await req.json() == {"model": MODEL}
            unloads += 1
            return web.json_response({**health(loaded=False), "status": "not loaded"})

        async with server(handler) as url:
            adapter = StrataBackend(BackendConfig.create(BackendKind.STRATA, "Strata", url))
            try:
                await BackendRuntime(adapter).unload_model(MODEL)
                assert unloads == 1
            finally:
                await adapter.close()

    asyncio.run(exercise())


def test_strata_hy4_flash_exposes_its_distinct_low_effort() -> None:
    async def exercise() -> None:
        async def handler(req: web.Request) -> web.Response:
            return web.json_response(
                {**health(), "family": "hy4-flash"} if req.path.endswith("/health") else inventory()
            )

        async with server(handler) as url:
            adapter = StrataBackend(BackendConfig.create(BackendKind.STRATA, "Strata", url))
            try:
                model = (await adapter.discover_models()).models[0]
                assert model.capabilities.reasoning_options == ("off", "low", "high", "max")
            finally:
                await adapter.close()

    asyncio.run(exercise())


@pytest.mark.parametrize("model_id,loaded", [("alias", True), ("previous-model", True), (MODEL, False)])
def test_strata_never_generates_with_an_unavailable_model(model_id: str, loaded: bool) -> None:
    async def exercise() -> None:
        async def handler(req: web.Request) -> web.Response:
            assert req.method == "GET"
            return web.json_response(
                health(loaded=loaded) if req.path.endswith("/health") else inventory(loaded=loaded)
            )

        async with server(handler) as url:
            config = BackendConfig.create(BackendKind.STRATA, "Strata", url)
            adapter = StrataBackend(config)
            try:
                with pytest.raises(BackendError) as error:
                    _ = [
                        event
                        async for event in adapter.stream(replace(request(config), model=ModelRef(config.id, model_id)))
                    ]
                assert error.value.category is BackendErrorCategory.INCOMPATIBLE
                if model_id != MODEL:
                    with pytest.raises(BackendError):
                        _ = [event async for event in adapter.load_model(model_id)]
                    with pytest.raises(BackendError):
                        await adapter.unload_model(model_id)
            finally:
                await adapter.close()

    asyncio.run(exercise())


@pytest.mark.parametrize("failure", ["wrong-model", "not-loaded", "http-error", "not-retained", "unsupported"])
def test_strata_load_requires_confirmation(failure: str) -> None:
    async def exercise() -> None:
        async def handler(req: web.Request) -> web.Response:
            if req.method == "GET":
                return web.json_response(
                    health(loaded=False) if req.path.endswith("/health") else inventory(loaded=False)
                )
            if failure == "http-error":
                return web.Response(status=500, text="SECRET server paths and prompt")
            response = {**health(), "status": "unsupported" if failure == "unsupported" else "loaded"}
            if failure == "wrong-model":
                response["model"] = "other"
            if failure == "not-loaded":
                response["loaded"] = False
            return web.json_response(response)

        async with server(handler) as url:
            adapter = StrataBackend(BackendConfig.create(BackendKind.STRATA, "Strata", url))
            try:
                with pytest.raises(BackendError) as error:
                    _ = [event async for event in adapter.load_model(MODEL)]
                assert error.value.category is BackendErrorCategory.LOAD_FAILURE
                assert "SECRET" not in str(error.value)
            finally:
                await adapter.close()

    asyncio.run(exercise())


@pytest.mark.parametrize("failure", ["wrong-model", "still-loaded", "unsupported", "not-retained"])
def test_strata_unload_requires_confirmation(failure: str) -> None:
    async def exercise() -> None:
        unloaded = False

        async def handler(req: web.Request) -> web.Response:
            nonlocal unloaded
            if req.method == "GET":
                loaded = not unloaded or failure == "not-retained"
                return web.json_response(
                    health(loaded=loaded) if req.path.endswith("/health") else inventory(loaded=loaded)
                )
            assert req.path.endswith("/unload")
            unloaded = True
            return web.json_response(
                {
                    **health(loaded=failure == "still-loaded"),
                    "status": "unsupported" if failure == "unsupported" else "unloaded",
                    "model": "other-model" if failure == "wrong-model" else MODEL,
                }
            )

        async with server(handler) as url:
            adapter = StrataBackend(BackendConfig.create(BackendKind.STRATA, "Strata", url))
            try:
                with pytest.raises(BackendError) as error:
                    await adapter.unload_model(MODEL)
                assert error.value.category is BackendErrorCategory.LOAD_FAILURE
            finally:
                await adapter.close()

    asyncio.run(exercise())


def test_strata_stream_preserves_history_images_reasoning_and_auth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STRATA_TEST_KEY", "test-secret")
    images = ImageStorage(tmp_path)
    image = images.store(image_bytes(), "test.png")
    received: list[dict[str, object]] = []

    async def exercise() -> None:
        async def handler(req: web.Request) -> web.StreamResponse:
            assert req.headers.get("Authorization") == "Bearer test-secret"
            if req.path.endswith("/health"):
                return web.json_response(health())
            if req.path.endswith("/models"):
                return web.json_response(inventory())
            received.append(await req.json())
            chunks: list[dict[str, object]] = [
                {"model": MODEL, "choices": [{"delta": {"reasoning_content": "Think"}}]},
                {"model": MODEL, "choices": [{"delta": {"content": "Answer"}, "finish_reason": "stop"}]},
                {"model": MODEL, "choices": [], "usage": {"prompt_tokens": 123, "completion_tokens": 5}},
            ]
            return web.Response(
                text="".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n",
                content_type="text/event-stream",
            )

        async with server(handler) as url:
            config = replace(BackendConfig.create(BackendKind.STRATA, "Strata", url), api_key_env="STRATA_TEST_KEY")
            adapter = StrataBackend(config, images=images)
            try:
                model = (await adapter.discover_models()).models[0]
                prepared = replace(
                    request(config),
                    messages=(
                        InferenceMessage("system", "Keep all history"),
                        InferenceMessage("user", "Original image", (image,)),
                        InferenceMessage("assistant", "Previous answer"),
                        InferenceMessage("user", "Follow-up"),
                    ),
                    capabilities=model.capabilities,
                    reasoning="max",
                )
                events = [event async for event in adapter.stream(prepared)]
                fragments = [event for event in events if isinstance(event, PredictionFragment)]
                assert [(event.content, event.is_reasoning) for event in fragments] == [
                    ("Think", True),
                    ("Answer", False),
                ]
                assert isinstance(events[-1], PredictionComplete)
                assert events[-1].metrics.prompt_tokens == 123
            finally:
                await adapter.close()

    asyncio.run(exercise())
    payload = received[0]
    assert payload["reasoning_effort"] == "max"
    assert payload["max_tokens"] == 4096
    messages = cast(list[dict[str, object]], payload["messages"])
    assert [message["role"] for message in messages] == ["system", "user", "assistant", "user"]
    assert messages[0]["content"] == "Keep all history" and messages[-1]["content"] == "Follow-up"
    parts = cast(list[dict[str, object]], messages[1]["content"])
    assert parts[0] == {"type": "text", "text": "Original image"}
    assert cast(dict[str, str], parts[1]["image_url"])["url"].startswith("data:image/png;base64,")


@pytest.mark.parametrize("key", [None, "", "SECRET\r\nInjected: true", "SECRET KEY", "SECRETé", "SECRET\udcff"])
def test_invalid_auth_fails_before_network(key: str | None, monkeypatch: pytest.MonkeyPatch) -> None:
    if key is None:
        monkeypatch.delenv("STRATA_TEST_KEY", raising=False)
    else:
        monkeypatch.setenv("STRATA_TEST_KEY", key)

    async def exercise() -> None:
        transport = HttpTransport("http://127.0.0.1:1/v1", api_key_env="STRATA_TEST_KEY")
        try:
            with pytest.raises(BackendError, match="environment variable") as error:
                _ = await transport.session()
            assert "SECRET" not in str(error.value)
        finally:
            await transport.close()

    asyncio.run(exercise())
