"""Local ComfyUI API, image persistence and isolation from chat requests."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import cast
from unittest.mock import patch

import httpx
import pytest
from aiohttp import web
from image_support import image_bytes
from inference_support import backend
from test_backends import server
from web_support import close_web_application, csrf_headers, noop, transport

from jouzetsu.backend_codec import backend_fingerprint
from jouzetsu.backend_http import json_object
from jouzetsu.backend_models import BackendConfig, BackendConfiguration, BackendKind, ModelRef
from jouzetsu.backend_protocol import BackendError
from jouzetsu.comfyui_backend import Workflow
from jouzetsu.config import ConfigStore
from jouzetsu.image_storage import ImageLimits
from jouzetsu.inference import ChatBusy, GenerationMode, JobPhase, RevisionConflict
from jouzetsu.inference_requests import prepare_job
from jouzetsu.models import ChatTitleSource, ImageDraft
from jouzetsu.state import AppState
from jouzetsu.storage import ChatStorage
from jouzetsu.web.application import WebApplication
from jouzetsu.web.view_models import chat_view
from jouzetsu.web.views.images import workflow_key

_WORKFLOW = "Sketch: ink"
_OUTPUT = {"filename": "test #1.png", "type": "temp", "subfolder": "my folder"}


def _graph(steps: int = 4) -> str:
    inputs = {"text": "{{prompt}}", "seed": "{{seed}}", "steps": steps}
    meta = {"jouzetsu": {"steps": {"min": 1, "max": 64}}}
    return json.dumps({"1": {"class_type": "Example", "inputs": inputs, "_meta": meta}})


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


@asynccontextmanager
async def _app(
    root: Path, handler: Callable[[web.Request], Awaitable[web.StreamResponse]]
) -> AsyncGenerator[tuple[AppState, ModelRef]]:
    async def route(req: web.Request) -> web.StreamResponse:
        if req.path.endswith("/system_stats"):
            return web.json_response({"system": {"comfyui_version": "0.50.0"}})
        return await handler(req)

    async with server(route) as url:
        store = ConfigStore.for_home(root)
        config = store.load()
        config.paths.comfyui_directory.mkdir()
        _ = (config.paths.comfyui_directory / f"{_WORKFLOW}.json").write_text(_graph())
        chat = backend()
        image = BackendConfig.create(BackendKind.COMFYUI, "Studio", url)
        config.backends = BackendConfiguration((chat, image), chat.id)
        store.save(config)
        state = AppState(config, ChatStorage(config.chats_file), config_store=store)
        try:
            await state.inference.refresh_backend(image.id)
            yield state, ModelRef(image.id, _WORKFLOW)
        finally:
            assert await state.shutdown()


def test_example_binds_only_designated_inputs_without_mutating_template() -> None:
    path = Path(__file__).parents[1] / "examples" / "comfyui" / "FLUX.2 Klein 4B.json"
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
    for key, invalid in (("8.value", "769"), ("11.batch_size", "0"), ("seed", "-1"), ("4.clip", "1")):
        with pytest.raises(ValueError):
            _ = workflow.bind(prompt, ((key, invalid),))
    assert workflow.graph == json.loads(path.read_text())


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
    with pytest.raises(ValueError, match="Canvas width"):
        _ = workflow.bind("test", (("size.value", "776"),))
    bound = workflow.bind("test", (("size.value", "784"),))
    assert bound["size"]["inputs"]["value"] == 784
    assert bound["b"]["inputs"] == {"width": ["size", 0], "steps": 200}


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
        async def handler(req: web.Request) -> web.Response:
            pytest.fail(f"unexpected request to {req.path}")

        async with _app(tmp_path, handler) as (state, workflow):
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
        async def handler(req: web.Request) -> web.Response:
            pytest.fail(f"unexpected request to {req.path}")

        async with _app(tmp_path, handler) as (state, workflow):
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
                async with httpx.AsyncClient(
                    transport=transport(web_app, client_ip="127.0.0.1"), base_url="http://test"
                ) as client:
                    page = await client.get(f"/chats/{chat.id}")
                    assert "Generate image" in page.text and "Studio / Sketch: ink" in page.text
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
                    assert "is-generated" in markup and "<b>flowers</b>" not in markup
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
                await close_web_application(web_app, state)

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
            with pytest.raises(ChatBusy):
                await runtime.free_memory(config.id, expected_fingerprint=backend_fingerprint(config))
            queued = await state.new_chat()
            second = await runtime.generate_image(queued.id, queued.revision, workflow, "another")
            await runtime.cancel(queued.id)
            await runtime.cancel(chat.id)
            assert second.phase is job.phase is JobPhase.CANCELLED
            assert paths == ["/v1/prompt", paths[1], f"{paths[1]}/cancel"] and paths[1].startswith("/v1/api/jobs/")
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

        async with _app(tmp_path, handler) as (state, workflow):
            runtime = state.inference
            chats = [await state.new_chat() for _ in range(3)]
            first = await runtime.generate_image(chats[0].id, chats[0].revision, workflow, "first")
            try:
                await asyncio.wait_for(running.wait(), timeout=3)
                queued = await runtime.generate_image(chats[1].id, chats[1].revision, workflow, "second")
                path = state.config.paths.comfyui_directory / f"{_WORKFLOW}.json"
                _ = path.write_text(_graph(8))
                await runtime.refresh_backend(workflow.backend_id)
                latest = await runtime.generate_image(chats[2].id, chats[2].revision, workflow, "third")
                _ = path.rename(path.with_name("renamed.json"))
                await runtime.refresh_backend(workflow.backend_id)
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
            with pytest.raises(BackendError, match="active work"):
                await state.inference.free_memory(config.id, expected_fingerprint=fingerprint)
            assert not releases
            busy = False
            chat = await state.new_chat()
            release = asyncio.create_task(state.inference.free_memory(config.id, expected_fingerprint=fingerprint))
            try:
                await asyncio.wait_for(releasing.wait(), timeout=3)
                with pytest.raises(BackendError, match="maintenance"):
                    _ = await state.inference.generate_image(chat.id, chat.revision, workflow, "prompt")
                assert state.inference.job(chat.id) is None
            finally:
                finish.set()
                await release
            assert releases == 1

    asyncio.run(exercise())
