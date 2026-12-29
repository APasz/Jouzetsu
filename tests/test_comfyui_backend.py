"""Local ComfyUI API, image persistence and isolation from chat requests."""

from __future__ import annotations

import asyncio
import hashlib
import json
import struct
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Literal, cast
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from aiohttp import web
from image_support import image_bytes
from inference_support import backend
from test_backends import server
from web_support import csrf_headers, noop, transport

from jouzetsu.backend_codec import backend_fingerprint
from jouzetsu.backend_http import HttpTransport, json_object
from jouzetsu.backend_models import BackendConfig, BackendConfiguration, BackendKind, ModelRef
from jouzetsu.backend_protocol import BackendError, BackendErrorCategory, ImageOperation, ImageProgress
from jouzetsu.chat_codec import encode_image_crop
from jouzetsu.comfyui_backend import Workflow
from jouzetsu.comfyui_progress import ComfyProgress
from jouzetsu.config import ConfigStore
from jouzetsu.image_storage import ImageLimits
from jouzetsu.inference import ChatBusy, GenerationJob, GenerationMode, JobPhase, RevisionConflict
from jouzetsu.inference_requests import prepare_job
from jouzetsu.models import ChatTitleSource, ImageCrop, ImageDraft
from jouzetsu.state import AppState
from jouzetsu.storage import ChatStorage
from jouzetsu.web.application import WebApplication
from jouzetsu.web.view_models import chat_view
from jouzetsu.web.views.chat import render_chat_fragment, render_chat_live_fragment
from jouzetsu.web.views.images import workflow_key

_EXAMPLES = Path(__file__).parents[1] / "examples" / "comfyui"
_EDIT_EXAMPLE = _EXAMPLES / "SDXL Image to image.json"
_WORKFLOW = "Sketch: ink"
_OUTPUT = {"filename": "test #1.png", "type": "temp", "subfolder": "my folder"}


def _graph(steps: int = 4, *, batch_size: int | None = None) -> str:
    inputs = {"text": "{{prompt}}", "seed": "{{seed}}", "steps": steps}
    meta = {"jouzetsu": {"steps": {"min": 1, "max": 64}}}
    graph: dict[str, object] = {"1": {"class_type": "Example", "inputs": inputs, "_meta": meta}}
    if batch_size is not None:
        graph["2"] = {"class_type": "EmptyLatentImage", "inputs": {"batch_size": batch_size}}
    return json.dumps(graph)


async def _submission(req: web.Request) -> dict[str, object]:
    assert req.method == "POST" and req.path.endswith("/prompt")
    return json_object(cast(object, await req.json()))


def _inputs(payload: dict[str, object]) -> dict[str, object]:
    graph = json_object(payload["prompt"])
    return json_object(json_object(graph["1"])["inputs"])


def _completed(req: web.Request, *images: dict[str, str]) -> web.Response:
    assert req.method == "GET" and "/api/jobs/" in req.path
    outputs = {"9": {"images": images or (_OUTPUT,)}}
    return web.json_response({"id": req.path.rsplit("/", 1)[-1], "status": "completed", "outputs": outputs})


async def _upload_receipt(req: web.Request, expected: bytes, *, reject: bool = False) -> web.Response:
    fields = await req.post()
    file = fields["image"]
    assert isinstance(file, web.FileField)
    assert file.content_type == "image/png"
    assert file.file.read() == expected and fields["subfolder"] == "jouzetsu"
    name = "../outside.png" if reject else file.filename
    return web.json_response({"name": name, "subfolder": fields["subfolder"], "type": "input"})


@asynccontextmanager
async def _app(
    root: Path,
    handler: Callable[[web.Request], Awaitable[web.StreamResponse]] | None = None,
    *,
    websocket: Callable[[web.Request], Awaitable[web.WebSocketResponse]] | None = None,
    graph: str | None = None,
    api_base: bool = False,
) -> AsyncGenerator[tuple[AppState, ModelRef]]:
    async def route(req: web.Request) -> web.StreamResponse:
        if req.path == ("/v1/api/ws" if api_base else "/v1/ws"):
            return await websocket(req) if websocket else web.Response(status=404)
        assert req.path.startswith("/v1/api/") and not req.path.startswith("/v1/api/api/")
        if req.path.endswith("/system_stats"):
            return web.json_response({"system": {"comfyui_version": "0.50.0"}})
        if handler is None:
            pytest.fail(f"unexpected request to {req.path}")
        return await handler(req)

    async with server(route) as url:
        store = ConfigStore.for_home(root)
        config = store.load()
        config.paths.comfyui_directory.mkdir()
        _ = (config.paths.comfyui_directory / f"{_WORKFLOW}.json").write_text(_graph() if graph is None else graph)
        chat = backend()
        image = BackendConfig.create(BackendKind.COMFYUI, "Studio", f"{url}/api/" if api_base else url)
        config.backends = BackendConfiguration((chat, image), chat.id)
        store.save(config)
        state = AppState(config, ChatStorage(config.chats_file), config_store=store)
        try:
            await state.inference.refresh_backend(image.id)
            yield state, ModelRef(image.id, _WORKFLOW)
        finally:
            assert await state.shutdown()


def _client(app: WebApplication, client_ip: str = "127.0.0.1") -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=transport(app, client_ip=client_ip), base_url="http://test")


def test_example_binds_only_designated_inputs_without_mutating_template() -> None:
    path = _EXAMPLES / "FLUX.2 Klein 4B.json"
    workflow = Workflow.load(path)
    prompt = 'café "{{seed}}" \n {"class_type": "other"}'
    first = workflow.bind(prompt)
    second = workflow.bind("second", (("8.value", "768"), ("10.steps", "7"), ("seed", "0")))
    assert first["4"]["inputs"] == {"text": prompt, "clip": ["2", 0]}
    assert second["4"]["inputs"] == {"text": "second", "clip": ["2", 0]}
    assert type(first["6"]["inputs"]["noise_seed"]) is int
    assert second["6"]["inputs"]["noise_seed"] == 0
    assert second["8"]["inputs"]["value"] == 768
    assert second["10"]["inputs"]["steps"] == 7
    assert second["10"]["inputs"]["width"] == second["11"]["inputs"]["width"] == ["8", 0]
    for key, invalid in (("8.value", "776"), ("11.batch_size", "0"), ("seed", "-1"), ("4.clip", "1")):
        with pytest.raises(ValueError):
            _ = workflow.bind(prompt, ((key, invalid),))
    assert workflow.graph == json.loads(path.read_text())


def test_integer_controls_accept_exact_whole_numbers_from_browser_number_fields() -> None:
    workflow = Workflow.load(_EXAMPLES / "FLUX.2 Klein 4B.json")
    graph = workflow.bind("test", (("11.batch_size", "3.0"), ("10.steps", "70e-1"), ("8.value", "7.68e2")))
    for node, name, expected in (("11", "batch_size", 3), ("10", "steps", 7), ("8", "value", 768)):
        value = graph[node]["inputs"][name]
        assert type(value) is int and value == expected
    for invalid in ("1.0000000000000001", "1e-99999", "1e99999", "NaN", "1.5", "bad"):
        with pytest.raises(ValueError, match="valid number"):
            _ = workflow.bind("test", (("11.batch_size", invalid),))
    with pytest.raises(ValueError, match="increment"):
        _ = workflow.bind("test", (("8.value", "776.0"),))
    with pytest.raises(ValueError, match="permitted range"):
        _ = workflow.bind("test", (("10.steps", "1e3"),))


def test_workflow_controls_override_detected_inputs_and_preserve_types(tmp_path: Path) -> None:
    path = tmp_path / "custom.json"
    controls = {
        "cfg": {"label": "Guidance", "max": 12, "step": 0.1},
        "denoise": False,
        "sampler_name": {"choices": ["euler", "heun"]},
        "enabled": {},
    }
    inputs = {"text": "{{prompt}}", "steps": 8, "cfg": 1.0, "denoise": 1.0, "sampler_name": "euler", "enabled": True}
    node = {"class_type": "KSampler", "inputs": inputs, "_meta": {"title": "Sampler", "jouzetsu": controls}}
    _ = path.write_text(json.dumps({"s": node}))
    workflow = Workflow.load(path)
    graph, settings = workflow.prepare("test", (("s.cfg", "2.3"), ("s.sampler_name", "heun"), ("s.enabled", "False")))
    assert graph["s"].get("_meta") == {"title": "Sampler"}
    assert {setting.label: setting.value for setting in settings} == {
        "Steps": 8,
        "Guidance": 2.3,
        "Sampler Name": "heun",
        "Enabled": False,
    }
    assert graph["s"]["inputs"]["enabled"] is False
    assert graph["s"]["inputs"]["denoise"] == 1.0
    for key, invalid in (
        ("cfg", "2.31"),
        ("cfg", "12.1"),
        ("cfg", "NaN"),
        ("denoise", "0"),
        ("sampler_name", "other"),
        ("enabled", "yes"),
        ("steps", "2.2"),
    ):
        with pytest.raises(ValueError):
            _ = workflow.bind("test", ((f"s.{key}", invalid),))
    with pytest.raises(ValueError, match="duplicate"):
        _ = workflow.bind("test", (("s.steps", "1"), ("s.steps", "2")))


def test_shared_and_fixed_seeds_across_nodes(tmp_path: Path) -> None:
    path = tmp_path / "multi.json"
    inputs = {"prompt": "{{prompt}}", "seed": "{{seed}}", "fixed": 23}
    _ = path.write_text(json.dumps({key: {"class_type": "Test", "inputs": inputs} for key in ("1", "2")}))
    workflow = Workflow.load(path)
    with patch("jouzetsu.image_generation.secrets.randbits", side_effect=[7, 9]):
        for seed in (7, 9):
            graph = workflow.bind("{{seed}}")
            for node in graph.values():
                assert node["inputs"] == {"prompt": "{{seed}}", "seed": seed, "fixed": 23}


def test_linked_controls_share_one_override_and_keep_unusual_constants_fixed(tmp_path: Path) -> None:
    path = tmp_path / "linked.json"
    meta = {"jouzetsu": {"width": {"label": "Canvas width", "step": 16}}}
    latent = {"width": ["size", 0], "height": 512, "batch_size": 1}
    graph = {
        "a": {"class_type": "EmptyLatentImage", "inputs": latent, "_meta": meta},
        "b": {"class_type": "Flux2Scheduler", "inputs": {"width": ["size", 0], "steps": 200}},
        "size": {"class_type": "PrimitiveInt", "inputs": {"value": 768}},
        "text": {"class_type": "CLIPTextEncode", "inputs": {"text": "{{prompt}}"}},
    }
    _ = path.write_text(json.dumps(graph))
    workflow = Workflow.load(path)
    assert [item.label for item in workflow.parameters] == ["Canvas width", "Height", "Batch size"]
    assert [item.key for item in workflow.parameters if item.is_batch_size] == ["a.batch_size"]
    with pytest.raises(ValueError, match="Canvas width"):
        _ = workflow.bind("test", (("size.value", "776"),))
    bound = workflow.bind("test", (("size.value", "784"),))
    assert bound["size"]["inputs"]["value"] == 784
    assert bound["b"]["inputs"] == {"width": ["size", 0], "steps": 200}


def test_linked_square_dimension_is_not_paired_with_an_unrelated_width(tmp_path: Path) -> None:
    path = tmp_path / "square.json"
    graph = {
        "size": {"class_type": "PrimitiveInt", "inputs": {"value": 768}},
        "a": {"class_type": "EmptyLatentImage", "inputs": {"width": ["size", 0], "height": ["size", 0]}},
        "b": {"class_type": "ImageScale", "inputs": {"width": 512, "height": 0}},
        "text": {"class_type": "CLIPTextEncode", "inputs": {"text": "{{prompt}}"}},
    }
    _ = path.write_text(json.dumps(graph))
    square, width = Workflow.load(path).parameters
    assert square.key == "size.value" and square.dimension is None
    assert width.dimension == "width"


def test_linked_batch_and_steps_apply_both_limits_in_either_order(tmp_path: Path) -> None:
    path = tmp_path / "shared.json"
    graph = {
        "count": {"class_type": "PrimitiveInt", "inputs": {"value": 4}},
        "batch": {"class_type": "RepeatLatentBatch", "inputs": {"amount": ["count", 0]}},
        "sampler": {"class_type": "KSampler", "inputs": {"steps": ["count", 0]}},
        "text": {"class_type": "CLIPTextEncode", "inputs": {"text": "{{prompt}}"}},
    }
    _ = path.write_text(json.dumps(graph))
    workflow = Workflow.load(path)
    (shared,) = workflow.parameters
    assert workflow.batch_size(workflow.resolve((("count.value", "3"),), has_source=False)) == 3
    _ = path.write_text(json.dumps(dict(reversed(graph.items()))))
    assert Workflow.load(path).parameters == (shared,)
    limit = ImageLimits().max_images_per_message
    assert not shared.is_batch_size and shared.maximum == limit
    with pytest.raises(ValueError, match="permitted range"):
        _ = shared.resolve(str(limit + 1))


def test_batch_control_follows_the_node_binding_even_with_custom_labels(tmp_path: Path) -> None:
    path = tmp_path / "repeat.json"
    graph = {
        "batch": {
            "class_type": "RepeatLatentBatch",
            "inputs": {"amount": 1},
            "_meta": {"jouzetsu": {"amount": {"label": "Copies", "max": 5, "step": 2}}},
        },
        "other": {
            "class_type": "Custom",
            "inputs": {"text": "{{prompt}}", "batch_size": 1},
            "_meta": {"jouzetsu": {"batch_size": {"label": "Copies", "min": 1, "max": 5, "step": 2}}},
        },
    }
    _ = path.write_text(json.dumps(graph))
    workflow = Workflow.load(path)
    batch, other = workflow.parameters
    assert batch.is_batch_size and not other.is_batch_size and not batch.shares_control_with(other)
    settings = workflow.resolve(((batch.key, "3"), (other.key, "5")), has_source=False)
    assert workflow.batch_size(settings) == 3


def test_batch_preview_includes_fixed_inputs_and_uses_the_largest_batch(tmp_path: Path) -> None:
    path = tmp_path / "branches.json"
    graph = {
        "fixed": {
            "class_type": "EmptyLatentImage",
            "inputs": {"batch_size": 4},
            "_meta": {"jouzetsu": {"batch_size": False}},
        },
        "variable": {"class_type": "RepeatLatentBatch", "inputs": {"amount": 2}},
        "text": {"class_type": "CLIPTextEncode", "inputs": {"text": "{{prompt}}"}},
    }
    _ = path.write_text(json.dumps(graph))
    workflow = Workflow.load(path)
    assert workflow.batch_size(workflow.resolve((), has_source=False)) == 4
    assert workflow.batch_size(workflow.resolve((("variable.amount", "6"),), has_source=False)) == 6


def test_source_scaler_recognises_explicit_megapixels_by_node_and_preserves_its_step(tmp_path: Path) -> None:
    path = tmp_path / "scale.json"
    controls = {"megapixels": {"label": "Area", "min": 0.25, "max": 4.0, "step": 0.05}}
    scale = {
        "class_type": "ImageScaleToTotalPixels",
        "inputs": {"image": ["1", 0], "megapixels": 1.0, "resolution_steps": 32},
        "_meta": {"jouzetsu": controls},
    }
    graph = {
        "1": {"class_type": "LoadImage", "inputs": {"image": "{{image}}"}},
        "2": scale,
        "3": {**scale, "class_type": "Other"},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": "{{prompt}}"}},
        "5": {**scale, "_meta": {"jouzetsu": {**controls, "resolution_steps": {}}}},
    }
    _ = path.write_text(json.dumps(graph))
    _, pixels, unrelated, adjustable, step = Workflow.load(path).parameters
    assert pixels.label == "Area" and pixels.source_scale_step == 32
    assert pixels.resolve("1.25") == 1.25
    assert unrelated.source_scale_step is None and not pixels.shares_control_with(unrelated)
    assert adjustable.source_scale_step is None and step.key == "5.resolution_steps"


def test_source_scaler_follows_primitive_links_only_for_unambiguous_fixed_steps(tmp_path: Path) -> None:
    path = tmp_path / "linked-scale.json"
    scale = {
        "class_type": "ImageScaleToTotalPixels",
        "inputs": {"image": ["join", 0], "megapixels": ["area", 0], "resolution_steps": ["step", 0]},
        "_meta": {"jouzetsu": {"megapixels": {"min": 0.25, "max": 4.0, "step": 0.05}}},
    }
    graph = {
        "source": {"class_type": "LoadImage", "inputs": {"image": "{{image}}"}},
        "join": {"class_type": "JoinImageWithAlpha", "inputs": {"image": ["source", 0]}},
        "scale": scale,
        "area": {"class_type": "PrimitiveFloat", "inputs": {"value": 1.0}},
        "step": {"class_type": "PrimitiveInt", "inputs": {"value": 32}},
        "text": {"class_type": "CLIPTextEncode", "inputs": {"text": "{{prompt}}"}},
    }
    _ = path.write_text(json.dumps(graph))
    workflow = Workflow.load(path)
    _, pixels = workflow.parameters
    assert pixels.key == "area.value" and pixels.source_scale_step == 32
    bound, _ = workflow.prepare("test", ((pixels.key, "1.25"),), source_name="input.png")
    assert bound["area"]["inputs"]["value"] == 1.25
    assert bound["scale"]["inputs"] == scale["inputs"]
    adjustable = {**graph["step"], "_meta": {"jouzetsu": {"value": {"label": "Pixel step"}}}}
    _ = path.write_text(json.dumps({**graph, "step": adjustable}))
    assert Workflow.load(path).parameters[1].source_scale_step is None
    for other in (
        {"class_type": "ImageScaleToTotalPixels", "inputs": {"image": ["source", 0], "megapixels": ["area", 0]}},
        {"class_type": "KSampler", "inputs": {"cfg": ["area", 0]}},
    ):
        _ = path.write_text(json.dumps({**graph, "other": other}))
        assert Workflow.load(path).parameters[1].source_scale_step is None


@pytest.mark.parametrize(
    "raw",
    [
        "{",
        "[]",
        '{"nodes":[]}',
        '{"1":{"class_type":"Test","inputs":{"text":"secret"}}}',
        _graph().replace('"steps": 4', '"steps": 3, "steps": 4'),
        _graph().replace('"steps": 4', '"steps": NaN'),
        _graph().replace('"steps": 4', '"steps": 1e999'),
        _graph().replace('"min": 1', '"minimum": 1'),
        _graph().replace('"min": 1', r'"label": "bad\ud800"'),
        _graph().replace('"steps": 4', '"steps": "a"').replace('"min": 1, "max": 64', '"choices": ["a", 2]'),
        _graph().replace('"min": 1', '"min": 9'),
        _graph().replace('"steps": 4', '"steps": ["2", 0]'),
        _graph().replace('"steps": 4', '"steps": "four"'),
        _graph().replace('"steps": {', '"seed": {'),
    ],
)
def test_rejects_malformed_or_unbound_workflow_files(tmp_path: Path, raw: str) -> None:
    path = tmp_path / "example.json"
    _ = path.write_text(raw)
    with pytest.raises(BackendError, match="example.json") as exc:
        Workflow.load(path)
    assert "secret" not in str(exc.value)


def test_invalid_workflow_does_not_block_valid_files_or_keep_a_stale_graph(tmp_path: Path) -> None:
    async def exercise() -> None:
        async with _app(tmp_path) as (state, workflow):
            chat = await state.new_chat()
            directory = state.config.paths.comfyui_directory
            runtime = state.inference
            other = directory / "other.json"
            _ = other.write_text(_graph())
            path = directory / f"{_WORKFLOW}.json"
            _ = path.write_text("PRIVATE INVALID DATA")
            await runtime.refresh_backend(workflow.backend_id)
            discovery = runtime.discovery(workflow.backend_id)
            assert discovery is not None and discovery.server_version == "0.50.0"
            assert len(discovery.warnings) == 1 and path.name in discovery.warnings[0]
            assert "PRIVATE" not in discovery.warnings[0]
            assert [item.label for item in chat_view(state, chat.id).image_workflows] == ["Studio / other"]
            with pytest.raises(BackendError, match="unavailable"):
                _ = await runtime.generate_image(chat.id, chat.revision, workflow, "prompt")
            _ = path.write_text(_graph())
            await runtime.refresh_backend(workflow.backend_id)
            refreshed = runtime.discovery(workflow.backend_id)
            assert refreshed is not None and not refreshed.warnings
            assert len(chat_view(state, chat.id).image_workflows) == 2

    asyncio.run(exercise())


def test_failed_directory_refresh_blocks_stale_workflows_until_recovery(tmp_path: Path) -> None:
    async def exercise() -> None:
        async with _app(tmp_path) as (state, workflow):
            chat = await state.new_chat()
            runtime = state.inference
            with (
                patch.object(Path, "iterdir", side_effect=PermissionError),
                pytest.raises(BackendError, match="directory"),
            ):
                await runtime.refresh_backend(workflow.backend_id)
            assert not chat_view(state, chat.id).image_workflows
            with pytest.raises(BackendError, match="directory"):
                _ = await runtime.generate_image(chat.id, chat.revision, workflow, "prompt")
            assert runtime.job(chat.id) is None
            await runtime.refresh_backend(workflow.backend_id)
            assert chat_view(state, chat.id).image_workflows

    asyncio.run(exercise())


def test_image_web_request_preserves_draft_and_text_profile(tmp_path: Path) -> None:
    async def exercise() -> None:
        prompt = '  Paint "red" <b>flowers</b> {{seed}}\n'
        second = {"filename": "test #2.png", "type": "output", "subfolder": ""}
        outputs = (_OUTPUT, second)
        images = {_OUTPUT["filename"]: image_bytes(), second["filename"]: image_bytes(color="blue")}
        downloads: list[dict[str, str]] = []
        submitted: list[dict[str, object]] = []
        waiting = asyncio.Event()

        async def handler(req: web.Request) -> web.Response:
            if req.path.endswith("/prompt"):
                payload = await _submission(req)
                submitted.append(payload)
                return web.json_response({"prompt_id": payload["prompt_id"]})
            if req.path.endswith("/view"):
                downloads.append(dict(req.query))
                return web.Response(body=images[req.query["filename"]])
            await waiting.wait()
            assert req.path.endswith(f"/api/jobs/{submitted[-1]['prompt_id']}")
            return _completed(req, *outputs) if len(submitted) == 1 else _completed(req, second)

        async with _app(tmp_path, handler) as (state, workflow):
            chat = await state.new_chat()
            runtime = state.inference
            selected = chat.inference.selected_model
            assert selected is not None
            _ = await runtime.send_message(chat.id, chat.revision, "test", "private context", generate=False)
            _ = await runtime.update_draft(chat.id, chat.draft_revision, "ongoing draft")
            web_app = WebApplication(state.config, state, on_startup=noop, on_shutdown=noop)
            try:
                async with _client(web_app) as client:
                    page = await client.get(f"/chats/{chat.id}")
                    assert "Generate image" in page.text and "Studio / Sketch: ink" in page.text
                    assert f"/settings/backends/{workflow.backend_id}/free-memory" in page.text
                    form = {
                        "chat_id": chat.id,
                        "revision": str(chat.revision),
                        "workflow": workflow_key(workflow.backend_id, workflow.model_id),
                        "prompt": prompt,
                        "parameter.1.steps": "10",
                        "parameter.seed": "1357924680",
                    }
                    url = "/chat/generate-image"
                    assert (await client.post(url, data=form)).status_code == 403
                    headers = csrf_headers(page)
                    invalid_inputs = {**form, "parameter.1.steps": "65"}
                    assert (await client.post(url, data=invalid_inputs, headers=headers)).status_code == 400
                    assert runtime.job(chat.id) is None
                    for invalid in (
                        "../outside",
                        f"{workflow.backend_id}:../outside",
                        f"{selected.backend_id}:{selected.model_id}",
                    ):
                        assert (
                            await client.post(url, data={**form, "workflow": invalid}, headers=headers)
                        ).status_code == 400
                    assert (await client.post(url, data=form, headers=headers)).status_code == 303
                    job = runtime.job(chat.id)
                    assert job is not None and job.mode is GenerationMode.IMAGE
                    assert (await client.post(url, data=form, headers=headers)).status_code == 409
                    _ = await runtime.update_draft(chat.id, 0, "Next image", workflow=workflow)
                    pending = chat_view(state, chat.id)
                    assert pending.image_job_id == job.id and pending.image_preview_url is None
                    assert pending.live_response is not None and pending.live_response.content == prompt
                    assert pending.streaming_text_message is None
                    assert "&lt;b&gt;flowers&lt;/b&gt;" in repr(render_chat_fragment(pending))
                    live = repr(render_chat_live_fragment(pending))
                    assert f'data-image-job-id="{job.id}"' in live
                    assert "flowers" not in live and "data-live-streaming-message-id" not in live
                    waiting.set()
                    await job.wait()
                    assert job.phase is JobPhase.FINISHED
                    assert len(submitted) == 1
                    inputs = _inputs(submitted[0])
                    assert inputs == {"text": prompt, "seed": 1357924680, "steps": 10}
                    assert "private context" not in str(submitted) and "ongoing draft" not in str(submitted)
                    saved = state.storage.load_all()[0]
                    result = saved.messages[-1]
                    assert saved.inference.selected_model == selected and saved.draft == "ongoing draft"
                    assert saved.image_draft == ImageDraft(workflow, "Next image", 1)
                    assert (
                        result.is_generated_image
                        and result.content == prompt
                        and result.attributions[0].model == workflow
                    )
                    assert saved.title_source is ChatTitleSource.AUTO and not saved.has_images
                    assert saved.fork_through(result.id).messages[-1].images == result.images
                    assert tuple(downloads) == outputs
                    for attachment, (name, data) in zip(result.images, images.items(), strict=True):
                        assert attachment.name == name
                        assert (await client.get(f"/images/{attachment.id}")).content == data
                    markup = (await client.get(f"/chats/{chat.id}")).text
                    assert 'data-generated-image="true"' in markup and "<b>flowers</b>" not in markup
                    assert "&lt;b&gt;flowers&lt;/b&gt;" in markup
                    assert f'data-testid="regenerate-image-{result.id}"' in markup
                    details = await client.get(f"/fragments/messages/{result.id}/details?chat_id={chat.id}")
                    assert details.status_code == 200
                    assert "Generation time" in details.text and "48 × 32" in details.text
                    assert "Seed" in details.text and str(inputs["seed"]) in details.text
                    for action in ("edit-message", "regenerate-message", "continue-message", "merge-message"):
                        assert f'data-testid="{action}-{result.id}"' not in markup
                    regenerate = f"/messages/{result.id}/regenerate-image"
                    request_data = {"chat_id": chat.id, "revision": str(chat.revision), "prompt": "ignored"}
                    waiting.clear()
                    assert (await client.post(regenerate, data=request_data, headers=headers)).status_code == 303
                    replacement = runtime.job(chat.id)
                    assert replacement is not None and replacement.replacement_id == result.id
                    assert chat.messages[-1] == result and chat_view(state, chat.id).live_response is None
                    waiting.set()
                    await replacement.wait()
                    assert replacement.phase is JobPhase.FINISHED and _inputs(submitted[1])["text"] == prompt
                    assert chat.messages[-1].id == result.id and chat.messages[-1].images == result.images[1:]
                    for thumbnail in (False, True):
                        assert not state.images.path_for(result.images[0], thumbnail=thumbnail).exists()
                        assert state.images.path_for(result.images[1], thumbnail=thumbnail).exists()
                    with pytest.raises(ValueError, match="cannot be edited"):
                        result.update_content("changed")
                    following = saved.add_message("assistant", "unrelated")
                    with pytest.raises(ValueError, match="cannot be merged"):
                        saved.merge_message_with_previous(following.id)
                    for mode in (GenerationMode.TITLE, GenerationMode.REPLY):
                        request = prepare_job(
                            saved, mode, state.config.backends.backend(selected.backend_id), state.config.generation
                        ).request
                        assert all(not msg.images and prompt != msg.content for msg in request.messages)
            finally:
                waiting.set()
                web_app.close_event_streams()

    asyncio.run(exercise())


def test_regeneration_replaces_only_the_original_batch_after_successful_save(tmp_path: Path) -> None:
    async def exercise() -> None:
        submitted: list[dict[str, object]] = []

        async def handler(req: web.Request) -> web.Response:
            if req.path.endswith("/prompt"):
                payload = await _submission(req)
                submitted.append(_inputs(payload))
                return web.json_response({"prompt_id": payload["prompt_id"]})
            if req.path.endswith("/view"):
                return web.Response(body=image_bytes(color="red" if len(submitted) == 1 else "blue"))
            if len(submitted) == 2:
                return web.json_response({"id": req.path.split("/")[-1], "status": "failed"})
            return _completed(req)

        async with _app(tmp_path, handler) as (state, workflow):
            chat = await state.new_chat()
            runtime = state.inference
            inputs = (("1.steps", "12"), ("seed", "0"))
            initial = await runtime.generate_image(chat.id, chat.revision, workflow, "original", inputs)
            await initial.wait()
            _ = await runtime.send_message(chat.id, chat.revision, "test", "later", generate=False)
            _ = await runtime.update_draft(chat.id, 0, "another", workflow=workflow, image_inputs=(("1.steps", "6"),))
            await runtime.flush_drafts()
            before = chat.copy()
            original, later = before.messages
            with pytest.raises(ValueError, match="generated image"):
                _ = await runtime.regenerate_image(chat.id, chat.revision, later.id)
            with pytest.raises(RevisionConflict):
                _ = await runtime.regenerate_image(chat.id, chat.revision - 1, original.id)
            with patch("jouzetsu.image_generation.secrets.randbits", side_effect=[91, 92]):
                failed = await runtime.regenerate_image(chat.id, chat.revision, original.id)
                await failed.wait()
                assert failed.phase is JobPhase.FAILED and chat == before
                with patch.object(type(state.persistence), "save_chat_candidate", side_effect=OSError("full")):
                    job = await runtime.regenerate_image(chat.id, chat.revision, original.id)
                    await job.wait()
                assert job.phase is JobPhase.SAVE_FAILED and chat == before == state.storage.load_all()[0]
                await runtime.retry_save(chat.id)
            assert submitted == [{"text": "original", "seed": seed, "steps": 12} for seed in (0, 91, 92)]
            assert job.phase is JobPhase.FINISHED and chat.revision == before.revision + 1
            assert state.storage.load_all()[0] == chat
            assert chat.image_draft == before.image_draft
            result, following = chat.messages
            assert following == later
            assert result.id == original.id and result.created_at == original.created_at
            assert result.images != original.images and result.content == original.content
            assert result.image_generation is not None and result.image_generation.duration_seconds >= 0
            assert {item.key: item.value for item in result.image_generation.settings} == {"1.steps": 12, "seed": 92}
            assert chat.fork_through(result.id).messages[0].image_generation == result.image_generation
            path = state.config.paths.comfyui_directory / f"{_WORKFLOW}.json"
            _ = path.write_text(_graph().replace('"max": 64', '"max": 8'))
            await runtime.refresh_backend(workflow.backend_id)
            with pytest.raises(ValueError, match="Steps"):
                _ = await runtime.regenerate_image(chat.id, chat.revision, original.id)
            _ = path.write_text(_graph().replace('"{{seed}}"', "23"))
            await runtime.refresh_backend(workflow.backend_id)
            with pytest.raises(ValueError, match="random seed"):
                _ = await runtime.regenerate_image(chat.id, chat.revision, original.id)
            assert len(submitted) == 3 and state.storage.load_all()[0] == chat

    asyncio.run(exercise())


def test_cancel_only_targets_the_submitted_job_and_does_not_commit(tmp_path: Path) -> None:
    async def exercise() -> None:
        paths: list[str] = []
        polling = asyncio.Event()

        async def handler(req: web.Request) -> web.Response:
            paths.append(req.path)
            if req.path.endswith("/prompt"):
                return web.json_response({"prompt_id": (await _submission(req))["prompt_id"]})
            if req.path.endswith("/cancel"):
                return web.json_response({"cancelled": True})
            polling.set()
            return web.json_response({"id": req.path.split("/")[-1], "status": "in_progress"})

        async with _app(tmp_path, handler) as (state, workflow):
            runtime = state.inference
            config = state.config.backends.backend(workflow.backend_id)
            with pytest.raises(ValueError, match="default chat"):
                _ = replace(state.config.backends, default_backend_id=config.id)
            chat = await state.new_chat()
            with pytest.raises(ValueError, match="composer"):
                await runtime.select_backend(chat.id, chat.revision, config.id)
            with pytest.raises(RevisionConflict):
                _ = await runtime.generate_image(chat.id, chat.revision + 1, workflow, "prompt")
            job = await runtime.generate_image(chat.id, chat.revision, workflow, "prompt")
            await asyncio.wait_for(polling.wait(), timeout=3)
            assert not await runtime.can_unload(config.id)
            with pytest.raises(ChatBusy):
                await runtime.free_memory(config.id, expected_fingerprint=backend_fingerprint(config))
            queued = await state.new_chat()
            second = await runtime.generate_image(queued.id, queued.revision, workflow, "another")
            await runtime.cancel(queued.id)
            await runtime.cancel(chat.id)
            assert second.phase is job.phase is JobPhase.CANCELLED
            assert paths == ["/v1/api/prompt", paths[1], f"{paths[1]}/cancel"] and paths[1].startswith("/v1/api/jobs/")
            assert not chat.messages and not queued.messages

    asyncio.run(exercise())


def test_queued_image_uses_submitted_workflow_after_refresh(tmp_path: Path) -> None:
    async def exercise() -> None:
        submitted: list[int] = []
        running = asyncio.Event()
        finish = asyncio.Event()

        async def handler(req: web.Request) -> web.Response:
            if req.path.endswith("/prompt"):
                payload = await _submission(req)
                steps = _inputs(payload)["steps"]
                assert type(steps) is int
                submitted.append(steps)
                return web.json_response({"prompt_id": payload["prompt_id"]})
            if req.path.endswith("/view"):
                return web.Response(body=image_bytes())
            running.set()
            await finish.wait()
            return _completed(req)

        async with _app(tmp_path, handler, graph=_graph(batch_size=2)) as (state, workflow):
            runtime = state.inference
            state.images.limits = ImageLimits(max_images_per_message=3)
            chats = [await state.new_chat() for _ in range(3)]
            first = await runtime.generate_image(chats[0].id, chats[0].revision, workflow, "first")
            try:
                await asyncio.wait_for(running.wait(), timeout=3)
                # Preview sizing must not require a second inventory lookup during a refresh.
                with patch.object(runtime, "discovery", return_value=None):
                    queued = await runtime.generate_image(
                        chats[1].id, chats[1].revision, workflow, "second", (("2.batch_size", "5.0"),)
                    )
                path = state.config.paths.comfyui_directory / f"{_WORKFLOW}.json"
                _ = path.write_text(_graph(8))
                await runtime.refresh_backend(workflow.backend_id)
                latest = await runtime.generate_image(chats[2].id, chats[2].revision, workflow, "third")
                _ = path.rename(path.with_name("renamed.json"))
                await runtime.refresh_backend(workflow.backend_id)
                assert [chat_view(state, item.id).image_batch_size for item in chats] == [2, 3, 1]
                assert queued.request.image_inputs == (("2.batch_size", "5.0"),)
                chat = await state.new_chat()
                assert [item.label for item in chat_view(state, chat.id).image_workflows] == ["Studio / renamed"]
                with pytest.raises(BackendError, match="unavailable"):
                    _ = await runtime.generate_image(chat.id, chat.revision, workflow, "removed")
                assert submitted == [4]
            finally:
                finish.set()
            for job in (first, queued, latest):
                await job.wait()
                assert job.phase is JobPhase.FINISHED
            assert submitted == [4, 4, 8]

    asyncio.run(exercise())


@contextmanager
def _job_requests(*responses: dict[str, object] | BackendError, poll_seconds: float = 0) -> Generator[AsyncMock]:
    request = AsyncMock(side_effect=responses)
    with (
        patch("jouzetsu.comfyui_backend._POLL_SECONDS", poll_seconds),
        patch("jouzetsu.comfyui_backend.uuid4", return_value="job"),
        patch.object(HttpTransport, "json_request", request),
    ):
        yield request


def _timeouts(count: int) -> Generator[BackendError]:
    for _ in range(count):
        yield BackendError(BackendErrorCategory.TIMEOUT, "timeout")


@pytest.mark.parametrize("accepted", [False, True])
def test_image_timeout_explains_last_confirmed_stage_in_chat(tmp_path: Path, accepted: bool) -> None:
    async def exercise() -> None:
        async with _app(tmp_path) as (state, workflow):
            chat = await state.new_chat()
            receipt: tuple[dict[str, object], ...] = ({"prompt_id": "job"},) if accepted else ()
            cancel_error = BackendError(BackendErrorCategory.TIMEOUT, "cancel timeout")
            with _job_requests(*receipt, *_timeouts(3 if accepted else 1), cancel_error) as request:
                job = await state.inference.generate_image(chat.id, chat.revision, workflow, "private prompt")
                await job.wait()
            polls = ["GET"] * 3 if accepted else []
            assert [call.args[0] for call in request.call_args_list] == ["POST", *polls, "POST"]
            assert request.call_args.args[1].endswith("/api/jobs/job/cancel")
            assert job.error is not None and job.error.category is BackendErrorCategory.TIMEOUT
            reason = (
                "accepted the image job but stopped responding" if accepted else "did not confirm the image job in time"
            )
            view = chat_view(state, chat.id)
            markup = repr(render_chat_fragment(view))
            assert reason in repr(render_chat_live_fragment(view))
            assert reason in markup and "Check the queue before you try again" in markup
            assert "private prompt" not in markup and not chat.messages
            await state.inference.dismiss_error(chat.id)
            assert reason not in repr(render_chat_fragment(chat_view(state, chat.id)))

    asyncio.run(exercise())


def test_status_timeouts_retry_the_same_job_and_reset_after_a_successful_read(tmp_path: Path) -> None:
    async def exercise() -> None:
        async def handler(req: web.Request) -> web.Response:
            assert req.path.endswith("/view")
            return web.Response(body=image_bytes())

        async with _app(tmp_path, handler) as (state, workflow):
            chat = await state.new_chat()
            with _job_requests(
                {"prompt_id": "job"},
                *_timeouts(2),
                {"id": "job", "status": "in_progress"},
                *_timeouts(2),
                {"id": "job", "status": "completed", "outputs": {"9": {"images": [_OUTPUT]}}},
            ) as request:
                job = await state.inference.generate_image(chat.id, chat.revision, workflow, "test")
                await job.wait()
            assert job.phase is JobPhase.FINISHED and len(chat.messages) == 1
            base = state.config.backends.backend(workflow.backend_id).base_url
            assert [call.args for call in request.call_args_list] == [
                ("POST", f"{base}/api/prompt"),
                *[("GET", f"{base}/api/jobs/job")] * 6,
            ]

    asyncio.run(exercise())


def test_status_retries_cannot_extend_the_job_deadline(tmp_path: Path) -> None:
    async def exercise() -> None:
        async with _app(tmp_path) as (state, workflow):
            chat = await state.new_chat()
            with (
                patch("jouzetsu.comfyui_backend._JOB_TIMEOUT_SECONDS", 0.1),
                _job_requests({"prompt_id": "job"}, *_timeouts(1), {"cancelled": True}, poll_seconds=1) as request,
            ):
                job = await state.inference.generate_image(chat.id, chat.revision, workflow, "test")
                await job.wait()
            assert job.error is not None and job.error.category is BackendErrorCategory.TIMEOUT
            assert "exceeded" in str(job.error)
            assert [call.args[0] for call in request.call_args_list] == ["POST", "GET", "POST"]
            assert request.call_args.args[1].endswith("/api/jobs/job/cancel")

    asyncio.run(exercise())


async def _image_failure(tmp_path: Path, handler: Callable[[web.Request], Awaitable[web.Response]]) -> str:
    async with _app(tmp_path, handler) as (state, workflow):
        chat = await state.new_chat()
        job = await state.inference.generate_image(chat.id, chat.revision, workflow, "test")
        await job.wait()
        assert job.phase is JobPhase.FAILED and not chat.messages
        message = str(state.session(chat.id).latest_error)
        assert "SECRET" not in message
        return message


@pytest.mark.parametrize(
    ("accepted", "status", "reason"),
    [
        (False, 400, "rejected the workflow"),
        (False, 500, "did not confirm the image job"),
        (True, 500, "could not report the job status"),
        (True, 404, "cannot find the image job"),
    ],
)
def test_image_http_errors_explain_the_operation_without_server_body(
    tmp_path: Path, accepted: bool, status: int, reason: str
) -> None:
    calls: list[str] = []

    async def handler(req: web.Request) -> web.Response:
        calls.append(req.path)
        if accepted and req.path.endswith("/prompt"):
            return web.json_response({"prompt_id": (await _submission(req))["prompt_id"]})
        if req.path.endswith("/cancel"):
            return web.json_response({"cancelled": False})
        return web.Response(status=status, text="SECRET traceback")

    message = asyncio.run(_image_failure(tmp_path, handler))
    assert reason in message and f"HTTP {status}" in message
    if not accepted and status == 400:
        assert calls == ["/v1/api/prompt"]


@pytest.mark.parametrize(
    ("exception_type", "node_type", "reason"),
    [
        ("torch.OutOfMemoryError", "KSampler", "ran out of memory"),
        ("FileNotFoundError", "VAELoader", "could not find a file"),
        ("RuntimeError", "VAEDecode", "decode the image"),
        ("RuntimeError", "VAEDecodeTiled", "decode the image"),
        ("RuntimeError", "SamplerCustom", "Image sampling failed"),
        ("RuntimeError", "KSampler", "Image sampling failed"),
        ("SECRET", "SECRET", "workflow failed"),
    ],
)
def test_workflow_failure_uses_only_known_error_fields(
    tmp_path: Path, exception_type: str, node_type: str, reason: str
) -> None:
    async def handler(req: web.Request) -> web.Response:
        if req.path.endswith("/prompt"):
            return web.json_response({"prompt_id": (await _submission(req))["prompt_id"]})
        assert req.method == "GET"
        error = {"exception_type": exception_type, "node_type": node_type, "exception_message": "SECRET"}
        return web.json_response({"id": req.path.split("/")[-1], "status": "failed", "execution_error": error})

    assert reason in asyncio.run(_image_failure(tmp_path, handler))


@pytest.mark.parametrize(
    "failure", ["partial", "job", "missing", "wrong_id", "invalid", "oversize", "batch", "count", "save"]
)
def test_failures_publish_no_partial_images_and_save_retry_does_not_resubmit(tmp_path: Path, failure: str) -> None:
    async def exercise() -> None:
        posted = 0
        cancelled: list[str] = []
        downloads = 0

        async def handler(req: web.Request) -> web.Response:
            nonlocal posted, downloads
            if req.path.endswith("/prompt"):
                posted += 1
                prompt_id = (await _submission(req))["prompt_id"]
                errors = {"2": {"error": "SECRET"}} if failure == "partial" else {}
                return web.json_response({"prompt_id": prompt_id, "node_errors": errors})
            if req.path.endswith("/view"):
                downloads += 1
                return web.Response(body=b"invalid" if failure == "invalid" else image_bytes())
            if req.path.endswith("/cancel"):
                cancelled.append(req.path)
                return web.json_response({"cancelled": False})
            outputs = {"9": {"images": [_OUTPUT]}}
            if failure in {"count", "batch"}:
                outputs["10"] = {"images": [_OUTPUT]}
            return web.json_response(
                {
                    "id": "wrong" if failure == "wrong_id" else req.path.split("/")[-1],
                    "status": "failed" if failure == "job" else "completed",
                    "execution_error": "SECRET",
                    "outputs": {} if failure == "missing" else outputs,
                }
            )

        async with _app(tmp_path, handler) as (state, workflow):
            chat = await state.new_chat()
            if failure == "oversize":
                state.images.limits = ImageLimits(max_image_bytes=10)
            if failure == "count":
                state.images.limits = ImageLimits(max_images_per_message=1)
            if failure == "batch":
                state.images.limits = ImageLimits(max_batch_bytes=len(image_bytes()))
            with patch.object(type(state.persistence), "save_chat_candidate", side_effect=OSError("full")):
                job = await state.inference.generate_image(chat.id, chat.revision, workflow, "test")
                await job.wait()
            assert not chat.messages
            if failure == "save":
                assert job.phase is JobPhase.SAVE_FAILED
                assert state.image_attachment(job.preview.images[0].id) == job.preview.images[0]
                await state.inference.retry_save(chat.id)
                assert len(chat.messages) == 1 and chat.messages[0].is_generated_image
            else:
                assert job.phase is JobPhase.FAILED and job.error is not None and "SECRET" not in str(job.error)
            assert posted == 1
            if failure in {"partial", "count"}:
                assert downloads == 0
            if failure == "partial":
                assert len(cancelled) == 1
            if failure == "batch":
                assert downloads == 1

    asyncio.run(exercise())


def test_queue_fragment_shows_only_active_job_metadata_in_execution_order(tmp_path: Path) -> None:
    async def exercise() -> None:
        polling = asyncio.Event()
        prompt_id = ""
        requests = 0

        async def handler(req: web.Request) -> web.Response:
            nonlocal prompt_id, requests
            if req.path.endswith("/prompt"):
                prompt_id = str((await _submission(req))["prompt_id"])
                return web.json_response({"prompt_id": prompt_id})
            if req.path.endswith("/cancel"):
                return web.json_response({"cancelled": True})
            if req.path == f"/v1/api/jobs/{prompt_id}":
                polling.set()
                return web.json_response({"id": prompt_id, "status": "pending"})
            assert req.method == "GET" and req.path == "/v1/api/jobs"
            assert set(req.query["status"].split(",")) == {"in_progress", "pending"}
            requests += 1
            return web.json_response(
                {
                    "jobs": [
                        {"id": "last", "status": "pending", "priority": 0, "extra_data": "SECRET"},
                        {"id": prompt_id, "status": "pending", "priority": -0.5, "create_time": 1700000000123},
                        {"id": "external", "status": "in_progress", "priority": 4, "prompt": "SECRET"},
                    ]
                }
            )

        async with _app(tmp_path, handler) as (state, workflow):
            chat = await state.new_chat()
            runtime = state.inference
            job = await runtime.generate_image(chat.id, chat.revision, workflow, "SECRET")
            await asyncio.wait_for(polling.wait(), timeout=3)
            app = WebApplication(state.config, state, on_startup=noop, on_shutdown=noop)
            url = f"/fragments/backends/{workflow.backend_id}/queue"
            try:
                async with _client(app) as local, _client(app, "192.0.2.1") as remote:
                    page = await local.get("/backends")
                    assert page.text.count("ComfyUI queue") == 1 and f'data-queue-url="{url}"' in page.text
                    assert (await remote.get(url)).status_code == 403
                    chat_backend = state.config.backends.chat_backends[0]
                    for other in (chat_backend.id, "missing"):
                        assert (await local.get(f"/fragments/backends/{other}/queue")).status_code == 404
                    assert not requests
                    response = await local.get(url, headers={"HX-Request": "true"})
                    assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
                    markup = response.text
                    assert "1 running · 2 pending" in markup and "SECRET" not in markup
                    assert markup.index("external") < markup.index(prompt_id) < markup.index("last")
                    assert _WORKFLOW in markup and 'data-queue-timestamp="1700000000.123"' in markup
                    assert runtime.job(chat.id) is job
                    await runtime.cancel(chat.id)
                    assert _WORKFLOW not in (await local.get(url)).text
                    config = state.config.backends.backend(workflow.backend_id)
                    await runtime.update_backend(replace(config, enabled=False))
                    assert "ComfyUI queue" not in (await local.get("/backends")).text
                    assert (await local.get(url)).status_code == 404
                    assert requests == 2
            finally:
                app.close_event_streams()

    asyncio.run(exercise())


@pytest.mark.parametrize("event", ["cancel", "disable", "shutdown"])
@pytest.mark.parametrize("readiness", [False, True])
def test_viewers_share_one_read_without_blocking_backend_edits(
    tmp_path: Path, event: Literal["cancel", "disable", "shutdown"], readiness: bool
) -> None:
    async def exercise() -> None:
        started = asyncio.Event()
        finish = asyncio.Event()
        requests = 0

        async def handler(req: web.Request) -> web.Response:
            nonlocal requests
            assert req.path.endswith("/prompt" if readiness else "/api/jobs")
            requests += 1
            started.set()
            await finish.wait()
            return web.json_response({"exec_info": {"queue_remaining": 0}} if readiness else {"jobs": []})

        async with _app(tmp_path, handler) as (state, workflow):
            runtime = state.inference
            config = state.config.backends.backend(workflow.backend_id)
            read = runtime.can_unload if readiness else runtime.backend_queue
            first = asyncio.create_task(read(config.id))
            second = asyncio.create_task(read(config.id))
            try:
                await asyncio.wait_for(started.wait(), timeout=3)
                if event == "cancel":
                    _ = first.cancel()
                    finish.set()
                    with pytest.raises(asyncio.CancelledError):
                        _ = await first
                    assert await second == (True if readiness else ())
                else:
                    if event == "disable":
                        await asyncio.wait_for(runtime.update_backend(replace(config, enabled=False)), timeout=3)
                    else:
                        assert await asyncio.wait_for(runtime.shutdown(), timeout=3)
                    unavailable = False if readiness else None
                    assert await first is unavailable and await second is unavailable
                assert requests == 1
            finally:
                finish.set()

    asyncio.run(exercise())


def test_queue_failures_do_not_expose_responses_or_change_discovery(tmp_path: Path) -> None:
    async def exercise() -> None:
        async def handler(req: web.Request) -> web.Response:
            assert req.method == "GET" and req.path.endswith("/api/jobs")
            return response

        async with _app(tmp_path, handler) as (state, workflow):
            runtime = state.inference
            health = runtime.health(workflow.backend_id)
            for response in (
                web.Response(status=500, text="SECRET"),
                web.json_response({"jobs": "SECRET"}),
                web.json_response({"jobs": [{"id": "SECRET", "status": "completed", "priority": 1}]}),
                web.json_response({"jobs": [{"id": "SECRET", "status": "pending", "priority": True}]}),
                web.json_response(
                    {"jobs": [{"id": "SECRET", "status": "pending", "priority": 1, "create_time": 10**400}]}
                ),
            ):
                with pytest.raises(BackendError) as exc:
                    _ = await runtime.backend_queue(workflow.backend_id)
                assert "SECRET" not in str(exc.value)
            response = web.json_response({"jobs": []})
            assert await runtime.backend_queue(workflow.backend_id) == ()
            assert runtime.health(workflow.backend_id) == health
            assert runtime.discovery_error(workflow.backend_id) is None

    asyncio.run(exercise())


def test_manual_memory_release_checks_external_queue_and_fingerprint(tmp_path: Path) -> None:
    async def exercise() -> None:
        busy = True
        releases = 0
        releasing = asyncio.Event()
        finish = asyncio.Event()

        async def handler(req: web.Request) -> web.Response:
            nonlocal releases
            if req.path.endswith("/prompt"):
                return web.json_response({"exec_info": {"queue_remaining": int(busy)}})
            assert req.path.endswith("/free") and await req.json() == {"free_memory": True, "unload_models": True}
            releases += 1
            releasing.set()
            await finish.wait()
            return web.Response()

        async with _app(tmp_path, handler) as (state, workflow):
            config = state.config.backends.backend(workflow.backend_id)
            with pytest.raises(RevisionConflict):
                await state.inference.free_memory(config.id, expected_fingerprint="stale")
            fingerprint = backend_fingerprint(config)
            assert not await state.inference.can_unload(config.id)
            with pytest.raises(BackendError, match="active work"):
                await state.inference.free_memory(config.id, expected_fingerprint=fingerprint)
            assert not releases
            busy = False
            assert await state.inference.can_unload(config.id)
            chat = await state.new_chat()
            release = asyncio.create_task(state.inference.free_memory(config.id, expected_fingerprint=fingerprint))
            try:
                await asyncio.wait_for(releasing.wait(), timeout=3)
                assert not await state.inference.can_unload(config.id)
                with pytest.raises(BackendError, match="maintenance"):
                    _ = await state.inference.generate_image(chat.id, chat.revision, workflow, "prompt")
                assert state.inference.job(chat.id) is None
            finally:
                finish.set()
                await release
            assert releases == 1

    asyncio.run(exercise())


def test_workflow_source_and_negative_prompt_are_explicit(tmp_path: Path) -> None:
    path = tmp_path / "Edit.json"
    workflow = Workflow.load(_EDIT_EXAMPLE)
    with pytest.raises(ValueError, match="source image"):
        _ = workflow.prepare("test")
    for inputs, expected in (
        ((), "blurry"),
        ((("negative_prompt", ""),), ""),
        ((("negative_prompt", "{{prompt}}"),), "{{prompt}}"),
    ):
        graph, settings = workflow.prepare("test", inputs, source_name="test.png")
        assert graph["2"]["inputs"]["image"] == "test.png"
        assert graph["3"]["inputs"]["text"] == expected
        assert "jouzetsu" not in graph["3"].get("_meta", {})
        assert {item.key: item.value for item in settings}["negative_prompt"] == expected
    with pytest.raises(ValueError, match="no longer accepts"):
        _ = workflow.prepare("test", (("image", "../outside.png"),), source_name="test.png")
    _ = path.write_text(_EDIT_EXAMPLE.read_text().replace("LoadImage", "Other"))
    with pytest.raises(BackendError, match="Invalid workflow"):
        _ = Workflow.load(path)


def test_draft_source_survives_omitted_picker_and_immediate_archival(tmp_path: Path) -> None:
    async def exercise() -> None:
        async with _app(tmp_path) as (state, workflow):
            chat = await state.new_chat()
            runtime = state.inference
            source = state.images.store(image_bytes(), "draft.png")
            revision = await runtime.update_draft(chat.id, 0, "edit", workflow=workflow, uploaded_source=source)
            _ = await runtime.update_draft(chat.id, revision, "new prompt", workflow=workflow)
            assert chat.image_draft_source == source
            await runtime.delete_chat(chat.id, chat.revision)
            assert not state.storage.unarchived_image_ids((source.id,))

    asyncio.run(exercise())


@pytest.mark.parametrize("crop", [None, ImageCrop(3, 2, 17, 23)])
def test_image_source_belongs_to_chat_and_survives_regeneration(tmp_path: Path, crop: ImageCrop | None) -> None:
    async def exercise() -> None:
        uploaded = image_bytes(format="JPEG", color="white") if crop else image_bytes()
        expected = image_bytes(size=(crop.width, crop.height), color="white") if crop else uploaded
        proceed = asyncio.Event()
        uploads = 0
        submitted: list[dict[str, object]] = []
        reject_upload = False

        async def handler(req: web.Request) -> web.Response:
            nonlocal uploads
            if req.path.endswith("/upload/image"):
                uploads += 1
                await proceed.wait()
                return await _upload_receipt(req, expected, reject=reject_upload)
            if req.path.endswith("/prompt"):
                payload = await _submission(req)
                submitted.append(json_object(payload["prompt"]))
                return web.json_response({"prompt_id": payload["prompt_id"]})
            if req.path.endswith("/view"):
                return web.Response(body=image_bytes(color="green"))
            return _completed(req)

        async with _app(tmp_path, handler, graph=_EDIT_EXAMPLE.read_text()) as (state, workflow):
            chat, other = await state.new_chat(), await state.new_chat()
            runtime = state.inference
            source = state.images.store(uploaded, "private name.jpg" if crop else "private name.png")
            _ = await runtime.update_draft(chat.id, 0, "edit", workflow=workflow, uploaded_source=source)
            with pytest.raises(ValueError, match="this chat"):
                _ = await runtime.generate_image(other.id, other.revision, workflow, "edit", source_id=source.id)
            with pytest.raises(ValueError, match="this chat"):
                _ = await runtime.update_draft(other.id, 0, "edit", workflow=workflow, source_id=source.id)
            app = WebApplication(state.config, state, on_startup=noop, on_shutdown=noop)
            try:
                async with _client(app) as client:
                    headers = csrf_headers(await client.get(f"/chats/{chat.id}"))
                    form = {
                        "chat_id": chat.id,
                        "revision": str(chat.revision),
                        "workflow": workflow_key(workflow.backend_id, workflow.model_id),
                        "prompt": "edit",
                        "source_id": source.id,
                        "parameter.negative_prompt": "avoid this",
                    }
                    url = "/chat/generate-image"
                    if crop:
                        invalid = json.dumps(encode_image_crop(replace(crop, top=source.height)))
                        bad = await client.post(url, data={**form, "source_crop": invalid}, headers=headers)
                        assert bad.status_code == 400 and runtime.job(chat.id) is None
                        form["source_crop"] = json.dumps(encode_image_crop(crop))
                    assert (await client.post(url, data=form, headers=headers)).status_code == 303
                    job = runtime.job(chat.id)
                    assert job
                    _ = await runtime.update_draft(chat.id, 1, "next", workflow=workflow, source_id="")
                    proceed.set()
                    await job.wait()
                    assert job.phase is JobPhase.FINISHED and not chat.image_draft_source
                    message = chat.messages[0]
                    details = await client.get(f"/fragments/messages/{message.id}/details?chat_id={chat.id}")
                    assert details.status_code == 200 and source.name in details.text
                    assert ("Source crop" in details.text) is bool(crop)
                    if crop:
                        assert "17 × 23 at (3, 2)" in details.text
            finally:
                proceed.set()
                app.close_event_streams()
            assert message.image_generation and message.image_generation.source == source
            assert message.image_generation.crop == crop
            assert state.images.read_original(source) == uploaded
            again = await runtime.regenerate_image(chat.id, chat.revision, message.id)
            await again.wait()
            assert again.phase is JobPhase.FINISHED
            saved = next(item for item in state.storage.load_all() if item.id == chat.id)
            assert saved == chat and saved.fork_through(message.id).image_source(source.id) == source
            assert saved.messages[0].image_generation and saved.messages[0].image_generation.crop == crop
            assert uploads == len(submitted) == 2
            name = f"{hashlib.sha256(expected).hexdigest()}.png"
            for graph in submitted:
                assert "private name" not in str(graph)
                if crop:
                    assert source.id not in str(graph)
                assert json_object(graph["2"])["inputs"] == {"image": f"jouzetsu/{name}"}
                assert json_object(json_object(graph["3"])["inputs"])["text"] == "avoid this"
            reject_upload = True
            failed = await runtime.regenerate_image(chat.id, chat.revision, message.id)
            await failed.wait()
            assert failed.phase is JobPhase.FAILED and len(submitted) == 2 and chat == saved
            _ = await runtime.delete_message_image(chat.id, chat.revision, message.id, 0, message.images[0].id)
            assert not state.images.path_for(source).exists()

    asyncio.run(exercise())


def test_cancelling_queued_and_running_edits_collects_only_released_sources(tmp_path: Path) -> None:
    async def exercise() -> None:
        running = asyncio.Event()
        cancelled: list[str] = []
        prompt_id = ""

        async def handler(req: web.Request) -> web.Response:
            nonlocal prompt_id
            if req.path.endswith("/upload/image"):
                return await _upload_receipt(req, image_bytes(color="blue"))
            if req.path.endswith("/prompt"):
                assert not prompt_id
                prompt_id = str((await _submission(req))["prompt_id"])
                return web.json_response({"prompt_id": prompt_id})
            if req.path.endswith("/cancel"):
                cancelled.append(req.path)
                return web.json_response({"cancelled": True})
            running.set()
            return web.json_response({"id": prompt_id, "status": "in_progress"})

        async with _app(tmp_path, handler, graph=_EDIT_EXAMPLE.read_text()) as (state, workflow):
            runtime = state.inference
            jobs: list[tuple[GenerationJob, Path]] = []
            for color in ("blue", "yellow"):
                chat = await state.new_chat()
                source = state.images.store(image_bytes(color=color), "draft.png")
                revision = await runtime.update_draft(chat.id, 0, "edit", workflow=workflow, uploaded_source=source)
                job = await runtime.generate_image(chat.id, chat.revision, workflow, "edit", source_id=source.id)
                _ = await runtime.update_draft(chat.id, revision, "edit", workflow=workflow, source_id="")
                jobs.append((job, state.images.path_for(source)))

            await asyncio.wait_for(running.wait(), 3)
            (active, first), (queued, second) = jobs
            assert first.exists() and second.exists()
            assert "Local #1" in chat_view(state, queued.chat_id).runtime_status.detail
            await runtime.cancel(queued.chat_id)
            assert queued.phase is JobPhase.CANCELLED and first.exists() and not second.exists()
            await runtime.cancel(active.chat_id)
            assert active.phase is JobPhase.CANCELLED and not first.exists()
            assert len(cancelled) == 1 and cancelled[0].endswith(f"/api/jobs/{prompt_id}/cancel")

    asyncio.run(exercise())


def test_slow_queue_lookup_does_not_block_job_completion(tmp_path: Path) -> None:
    async def exercise() -> None:
        lookup = asyncio.Event()
        release = asyncio.Event()

        async def handler(req: web.Request) -> web.Response:
            if req.path.endswith("/prompt"):
                return web.json_response({"prompt_id": (await _submission(req))["prompt_id"]})
            if req.path.endswith("/api/jobs"):
                lookup.set()
                await release.wait()
                return web.json_response({"jobs": []})
            if req.path.endswith("/view"):
                return web.Response(body=image_bytes())
            if lookup.is_set():
                return _completed(req)
            return web.json_response({"id": req.path.rsplit("/", 1)[-1], "status": "pending"})

        async with _app(tmp_path, handler) as (state, workflow):
            chat = await state.new_chat()
            try:
                with patch("jouzetsu.comfyui_backend._POLL_SECONDS", 0.01):
                    job = await state.inference.generate_image(chat.id, chat.revision, workflow, "test")
                    await asyncio.wait_for(lookup.wait(), 3)
                    await asyncio.wait_for(job.wait(), 0.75)
                    assert job.phase is JobPhase.FINISHED
            finally:
                release.set()

    asyncio.run(exercise())


def test_image_eta_uses_distinct_steps_from_the_current_node_only() -> None:
    progress = ComfyProgress("job", {key: {"class_type": "KSampler", "inputs": {}} for key in ("a", "b")})

    def sample(now: float, step: int, total: int = 10, node: str = "a") -> float | None:
        data = {"prompt_id": "job", "node": node, "value": step, "max": total}
        progress.update({"type": "progress", "data": data}, now=now)
        latest = progress.latest
        assert latest and latest.steps == (step, total) and latest.operation is ImageOperation.SAMPLING
        return latest.estimated_end_at

    assert sample(0, 0) is None
    assert sample(100, 1) is None
    assert sample(102, 2) == 118
    assert sample(103, 2) == 118
    assert sample(105, 6) == 109
    assert sample(106, 7, node="b") is None
    assert sample(110, 8, node="b") == 118
    assert sample(115, 1, node="b") is None
    assert sample(117, 2, total=5, node="b") is None
    assert sample(118, 3, total=5, node="b") == 120
    assert sample(120, 5, total=5, node="b") is None


def test_executing_resets_the_stage_before_steps_arrive() -> None:
    progress = ComfyProgress(
        "job",
        {
            "a": {"class_type": "VAEDecodeTiled", "inputs": {}},
            "b": {"class_type": "ImageUpscaleWithModel", "inputs": {}},
        },
    )

    def report(now: int, kind: str, **data: object) -> ImageProgress:
        progress.update({"type": kind, "data": {"prompt_id": "job", **data}}, now=now)
        assert progress.latest
        return progress.latest

    decoding = report(0, "executing", node="a")
    assert decoding.operation is ImageOperation.DECODING
    assert report(2, "progress", value=1, max=4).estimated_end_at is None
    estimate = report(4, "progress", node="a", value=2, max=4)
    assert estimate.estimated_end_at == 8 and estimate.stage_started_at == 0
    assert report(5, "executing", node="a") is estimate
    assert report(5, "executing", prompt_id="other", node="b") is estimate
    assert report(5, "progress", node="a", value=True, max=4) is estimate
    with pytest.raises(ValueError, match="step progress"):
        _ = report(5, "progress", node="a", value=5, max=4)
    assert progress.latest is estimate
    upscaling = report(6, "executing", node="b:1", display_node="b")
    assert upscaling.operation is ImageOperation.UPSCALING
    assert upscaling.steps is upscaling.estimated_end_at is None
    assert upscaling.stage_started_at == 6
    assert report(7, "progress", node="a", value=3, max=4) is upscaling
    assert report(8, "progress", node="b:1", value=2, max=4).estimated_end_at is None
    next_estimate = report(9, "progress", node="b:1", value=3, max=4)
    assert next_estimate.operation is ImageOperation.UPSCALING and next_estimate.estimated_end_at == 10
    reset = report(10, "progress", node="b:1", value=1, max=8)
    assert reset.operation is ImageOperation.UPSCALING and reset.estimated_end_at is None
    assert reset.stage_started_at == 10
    done = report(11, "executing", node=None)
    assert done.operation is done.steps is done.estimated_end_at is None
    assert report(12, "progress", node="b:1", value=2, max=8) is done
    assert report(13, "progress", value=2, max=8) is done


def test_image_eta_requires_a_finite_estimate_and_incomplete_step() -> None:
    progress = ImageProgress("running", operation=ImageOperation.DECODING, stage_started_at=1)
    for steps in (None, (0, 4), (4, 4)):
        with pytest.raises(ValueError, match="image estimate"):
            _ = replace(progress, steps=steps, estimated_end_at=5)
    for end in (float("inf"), float("nan"), 0):
        with pytest.raises(ValueError, match="image estimate"):
            _ = replace(progress, steps=(2, 4), estimated_end_at=end)
    with pytest.raises(ValueError, match="require an operation"):
        _ = ImageProgress("running", steps=(2, 4))
    with pytest.raises(ValueError, match="stage start time"):
        _ = ImageProgress("running", stage_started_at=float("nan"))


@pytest.mark.parametrize("api_base", [False, True])
def test_live_progress_is_job_scoped_and_http_completion_survives_socket_loss(tmp_path: Path, api_base: bool) -> None:
    async def exercise() -> None:
        socket_ready = asyncio.Event()
        progress_ready = asyncio.Event()
        disconnect = asyncio.Event()
        finish = asyncio.Event()
        prompt_id = ""
        client_id = ""
        preview = image_bytes(color="blue")

        async def socket(req: web.Request) -> web.WebSocketResponse:
            nonlocal client_id
            client_id = req.query["clientId"]
            ws = web.WebSocketResponse()
            _ = await ws.prepare(req)
            flags = json_object(cast(object, await ws.receive_json()))
            assert flags["data"] == {"supports_preview_metadata": True, "jouzetsu_batch_preview": True}
            socket_ready.set()
            await progress_ready.wait()
            await ws.send_json({"type": "executing", "data": {"prompt_id": prompt_id, "node": "1"}})
            await ws.send_json({"type": "progress", "data": {"prompt_id": prompt_id, "value": 1, "max": 8}})
            for job_id, media_type, frame in (
                ("unrelated", "image/png", image_bytes()),
                (prompt_id, "image/jpeg", image_bytes(format="JPEG")[:-10]),
                (prompt_id, "image/png", preview),
            ):
                metadata = json.dumps({"prompt_id": job_id, "image_type": media_type}).encode()
                await ws.send_bytes(struct.pack(">II", 4, len(metadata)) + metadata + frame)
                await ws.send_json({"type": "progress", "data": {"prompt_id": job_id, "value": 2, "max": 8}})
            await ws.send_json({"type": "progress", "data": {"prompt_id": "unrelated", "value": 7, "max": 8}})
            await disconnect.wait()
            _ = await ws.close()
            return ws

        async def handler(req: web.Request) -> web.Response:
            nonlocal prompt_id
            if req.path.endswith("/prompt"):
                await socket_ready.wait()
                payload = await _submission(req)
                prompt_id = str(payload["prompt_id"])
                assert payload["client_id"] == client_id
                return web.json_response({"prompt_id": prompt_id})
            if req.path.endswith("/api/jobs"):
                return web.json_response(
                    {
                        "jobs": [
                            {"id": "external", "status": "in_progress", "priority": 1},
                            {"id": prompt_id, "status": "pending", "priority": 2},
                        ]
                    }
                )
            if req.path.endswith("/view"):
                return web.Response(body=image_bytes())
            if not progress_ready.is_set():
                return web.json_response({"id": prompt_id, "status": "pending"})
            await finish.wait()
            return _completed(req)

        async with _app(tmp_path, handler, websocket=socket, api_base=api_base) as (state, workflow):
            chat = await state.new_chat()
            app = WebApplication(state.config, state, on_startup=noop, on_shutdown=noop)
            try:
                with patch("jouzetsu.comfyui_backend._POLL_SECONDS", 0.01):
                    job = await state.inference.generate_image(chat.id, chat.revision, workflow, "test")

                    async def wait_for_preview(*, with_eta: bool) -> None:
                        while True:
                            progress = job.image_progress
                            if progress and progress.preview and (progress.estimated_end_at is not None) == with_eta:
                                return
                            await asyncio.sleep(0.01)

                    async with asyncio.timeout(3):
                        while "ComfyUI #2" not in chat_view(state, chat.id).runtime_status.detail:
                            await asyncio.sleep(0.01)
                        progress_ready.set()
                        await wait_for_preview(with_eta=True)
                        disconnect.set()
                        await wait_for_preview(with_eta=False)
                    view = chat_view(state, chat.id)
                    assert view.image_progress and view.image_progress.operation is ImageOperation.PROCESSING
                    assert view.runtime_status.progress == 0.25
                    assert "Step 2/8" in repr(render_chat_live_fragment(view))
                    assert view.image_preview_url and view.image_preview_url in repr(render_chat_fragment(view))
                    async with _client(app) as client:
                        response = await client.get(view.image_preview_url)
                        assert response.content == preview and "no-store" in response.headers["cache-control"]
                        assert (await client.get(view.image_preview_url.replace(job.id, "other"))).status_code == 404
                        finish.set()
                        await job.wait()
                        assert (await client.get(view.image_preview_url)).status_code == 404
                    assert job.phase is JobPhase.FINISHED and job.image_progress is None
                    assert len(chat.messages) == 1 and len(chat.messages[0].images) == 1
            finally:
                progress_ready.set()
                disconnect.set()
                finish.set()
                app.close_event_streams()

    asyncio.run(exercise())
