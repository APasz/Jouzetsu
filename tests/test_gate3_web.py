"""Gate 3 HTTP contracts: explicit documents, shared revisions and access."""

from __future__ import annotations

import asyncio
import json
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Literal
from unittest.mock import patch

import httpx
import pytest
from app_support import WebHarness
from image_support import image_bytes
from inference_support import Plan, backend
from starlette.responses import FileResponse
from starlette.types import Receive, Scope, Send
from web_support import csrf_headers, transport

from jouzetsu.access import DEVICE_ID_COOKIE_NAME
from jouzetsu.backend_codec import backend_fingerprint
from jouzetsu.backend_models import BackendKind, GenerationAttribution, ModelRef, new_backend_id
from jouzetsu.config import ConfigStore, DeviceAccessSettings, encode_config
from jouzetsu.image_generation import ImageGeneration
from jouzetsu.inference import GenerationMode, RevisionConflict
from jouzetsu.inference_requests import prepare_job
from jouzetsu.models import AspectRatio, Chat, ImageCrop, ImageDraft, Message
from jouzetsu.runtime import ModelCapabilities
from jouzetsu.sampling import SamplingParameters
from jouzetsu.web.navigation import LAST_CHAT_COOKIE_NAME
from jouzetsu.web.ui_events import stream_events
from jouzetsu.web.views.images import workflow_key


def client(h: WebHarness, ip: str = "127.0.0.1") -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=transport(h.web, client_ip=ip), base_url="http://testserver")


@pytest.mark.parametrize("kind", list(BackendKind))
def test_backend_auth_settings_persist_and_replace_transport(tmp_path: Path, kind: BackendKind) -> None:
    async def exercise() -> None:
        h = WebHarness(tmp_path)
        try:
            async with client(h) as c:
                page = await c.get("/backends?tab=new")
                headers = csrf_headers(page)
                created = await c.post(
                    "/settings/backends/new",
                    data={
                        "kind": kind.value,
                        "name": "Test",
                        "base_url": "http://localhost:18090/v1",
                        "api_key_env": "TEST_KEY",
                    },
                    headers=headers,
                )
                assert created.status_code == 303
                backend = h.state.config.backends.backends[0]
                assert backend.api_key_env == "TEST_KEY"
                original = h.adapters[backend.id]
                page = await c.get(f"/backends?tab={backend.id}")
                assert 'name="api_key_env"' in page.text and 'value="TEST_KEY"' in page.text
                saved = await c.post(
                    f"/settings/backends/{backend.id}/save",
                    data={
                        "backend_fingerprint": backend_fingerprint(backend),
                        "name": "Test",
                        "base_url": backend.base_url,
                        "api_key_env": "OTHER_KEY",
                        "enabled": "true",
                        "concurrency_limit": "1",
                        "temperature": "0.7",
                        "top_p": "0.9",
                        "max_tokens": "128",
                    },
                    headers=headers,
                )
                assert saved.status_code == 303
                assert original.closed and h.adapters[backend.id] is not original
                persisted = ConfigStore.for_home(tmp_path).load().backends.backend(backend.id)
                assert persisted.api_key_env == "OTHER_KEY"
                assert persisted.kind is kind
                if kind is BackendKind.STRATA:
                    assert persisted.model_management is not None
        finally:
            await h.close()

    asyncio.run(exercise())


def snapshot(chat: Chat) -> dict[str, str]:
    return {
        "chat_id": chat.id,
        "revision": str(chat.revision),
        "draft_revision": str(chat.draft_revision),
    }


def test_fresh_install_has_no_backend_or_persisted_navigation(tmp_path: Path) -> None:
    async def exercise() -> None:
        h = WebHarness(tmp_path)
        async with client(h) as c:
            root = await c.get("/")
            chats = await c.get("/chats")
            assert root.status_code == chats.status_code == 200
            assert 'data-testid="new-chat-button"' in chats.text
            backends = await c.get("/backends")
            assert 'data-testid="add-backend-form"' in backends.text
            assert 'data-testid="add-backend-form"' not in chats.text
            assert not h.state.chats
            config = encode_config(h.state.config)
            assert not {"server", "host_stats"} & config.keys()
            assert "active_chat_id" not in json.dumps(config)
            assert not h.state.inference.configuration.backends
            created = await c.post("/chats/new", headers=csrf_headers(chats))
            assert created.status_code == 303
            assert created.headers["location"].startswith("/chats/")
        await h.close()

    asyncio.run(exercise())


def test_navigation_is_read_only_and_explicit_per_browser(tmp_path: Path) -> None:
    async def exercise() -> None:
        h = WebHarness(tmp_path)
        first, second = await h.state.new_chat(), await h.state.new_chat()
        config = h.state.config.config_file.read_bytes()
        async with client(h) as a, client(h) as b:
            page_a = await a.get(f"/chats/{first.id}")
            for _ in range(2):
                page_a, page_b = await asyncio.gather(a.get(f"/chats/{first.id}"), b.get(f"/chats/{second.id}"))
                assert f'data-chat-id="{first.id}"' in page_a.text
                assert f'data-chat-id="{second.id}"' in page_b.text
            edited = await a.post(
                f"/chats/{first.id}/rename",
                data={**snapshot(first), "title": "Only first"},
                headers=csrf_headers(page_a),
            )
            assert edited.status_code == 303
            assert edited.headers["location"] == f"/chats/{first.id}"
            assert second.title == "New chat"
            assert h.state.config.config_file.read_bytes() == config
            assert (await a.get("/fragments/chat")).status_code == 400
            assert (await a.get("/chats/missing")).status_code == 404
        await h.close()

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "action",
    (
        "rename",
        "generate-title",
        "edit",
        "delete",
        "truncate",
        "merge",
        "fork",
        "regenerate",
        "continue",
        "resend",
    ),
)
def test_stale_committed_mutations_are_rejected_without_notifications(tmp_path: Path, action: str) -> None:
    async def exercise() -> None:
        h = WebHarness(tmp_path)
        chat = await h.state.new_chat()
        await h.state.inference.send_message(chat.id, 0, "first", "One", generate=False)
        page_snapshot = snapshot(chat)
        await h.state.inference.edit_chat(
            chat.id,
            chat.revision,
            lambda candidate: candidate.set_manual_title("Current"),
        )
        saved = chat.to_dict()
        queue = h.web._event_broker.subscribe()  # pyright: ignore[reportPrivateUsage]
        async with client(h) as c:
            page = await c.get(f"/chats/{chat.id}")
            path = (
                f"/chats/{chat.id}/{action}"
                if action in {"rename", "generate-title"}
                else "/messages/edit"
                if action == "edit"
                else f"/messages/{chat.messages[0].id}/{action}"
            )
            result = await c.post(
                path,
                data={
                    **page_snapshot,
                    "message_id": chat.messages[0].id,
                    "content": "Rejected",
                    "title": "Rejected",
                },
                headers=csrf_headers(page),
            )
            # Wrong-role generation targets fail validation before revision checking.
            assert result.status_code in {400, 409}
            assert chat.to_dict() == saved
            assert queue.empty()
        await h.close()

    asyncio.run(exercise())


def test_shared_draft_has_separate_revision_and_preserves_images(
    tmp_path: Path,
) -> None:
    async def exercise() -> None:
        h = WebHarness(tmp_path)
        chat = await h.state.new_chat()
        image = h.state.images.store(image_bytes(), "one.png")
        await h.state.inference.update_draft(chat.id, 0, "Initial", (image,))
        async with client(h) as a, client(h) as b:
            page = await a.get(f"/chats/{chat.id}")
            page_b = await b.get(f"/chats/{chat.id}")
            draft = {
                "chat_id": chat.id,
                "draft_revision": "1",
                "draft": "First browser",
            }
            accepted = await a.post("/chat/draft", data=draft, headers=csrf_headers(page))
            stale = await b.post(
                "/chat/draft",
                data={**draft, "draft": "Stale browser"},
                headers=csrf_headers(page_b),
            )
            assert accepted.status_code == 200
            assert accepted.json() == {"draft_revision": 2}
            assert stale.status_code == 409
            assert chat.revision == 0 and chat.draft == "First browser"
            assert chat.draft_images == (image,)
            shared = await b.get(f"/fragments/chat?chat_id={chat.id}")
            assert "First browser" in shared.text
        await h.close()
        assert h.state.storage.load_all()[0].draft == "First browser"

    asyncio.run(exercise())


def test_image_draft_is_revisioned_and_persisted_independently(tmp_path: Path) -> None:
    async def exercise() -> None:
        h = WebHarness(tmp_path)
        chat = await h.state.new_chat()
        image = h.state.images.store(image_bytes(), "draft.png")
        await h.state.inference.update_draft(chat.id, 0, "Text draft", (image,))
        workflow = ModelRef(new_backend_id(), "Sketch: ink")
        prompt = "\n A sketch & <details>\n"
        form = {
            "chat_id": chat.id,
            "draft_revision": "0",
            "workflow": workflow_key(workflow.backend_id, workflow.model_id),
            "draft": prompt,
        }
        url = "/chat/image-draft"
        async with client(h) as c:
            headers = csrf_headers(await c.get(f"/chats/{chat.id}"))
            assert (await c.post(url, data=form)).status_code == 403
            invalid = await c.post(url, data={**form, "workflow": "invalid"}, headers=headers)
            assert invalid.status_code == 400
            for key, value in (("source_id", image.id), ("locked_ratio", "16:9")):
                duplicate = await c.post(url, data={**form, key: [value, value]}, headers=headers)
                assert duplicate.status_code == 400
            invalid_ratio = await c.post(url, data={**form, "locked_ratio": "0:9"}, headers=headers)
            assert invalid_ratio.status_code == 400
            form["locked_ratio"] = "16:9"
            saved = await c.post(url, data=form, headers=headers)
            assert saved.json() == {"draft_revision": 1}
            stale = await c.post(url, data={**form, "draft": "Stale"}, headers=headers)
            assert stale.status_code == 409
            assert chat.image_draft == ImageDraft(workflow, prompt, 1, locked_ratio=AspectRatio(16, 9))
            form["draft_revision"] = "1"
            crop = {"left": 4, "top": 5, "width": 32, "height": 18}
            form["source_crop"] = json.dumps(crop)
            assert (await c.post(url, data=form, headers=headers)).status_code == 400
            form["source_id"] = image.id
            for value in (
                "null",
                "bad",
                "{}",
                '{"left":0,"left":4,"top":5,"width":32,"height":18}',
                json.dumps({**crop, "top": True}),
                json.dumps({**crop, "width": 45}),
            ):
                invalid_crop = await c.post(url, data={**form, "source_crop": value}, headers=headers)
                assert invalid_crop.status_code == 400
            saved = await c.post(url, data=form, headers=headers)
            assert saved.json() == {"draft_revision": 2}
            assert chat.image_draft == ImageDraft(
                workflow, prompt, 2, (), image, AspectRatio(16, 9), ImageCrop(4, 5, 32, 18)
            )
            assert chat.draft == "Text draft" and chat.draft_images == (image,)
            assert chat.draft_revision == 1 and chat.revision == 0 and not chat.messages
        await h.close()
        assert h.state.storage.load_all() == [chat]

    asyncio.run(exercise())


def test_source_upload_returns_its_own_revision_and_rejects_stale_replacements(tmp_path: Path) -> None:
    async def exercise() -> None:
        h = WebHarness(tmp_path)
        chat = await h.state.new_chat()
        url = f"/chats/{chat.id}/images"
        form = {
            "chat_id": chat.id,
            "draft_revision": "0",
            "workflow": workflow_key(new_backend_id(), "Edit"),
            "prompt": "Sketch",
        }
        async with client(h) as c:
            headers = {**csrf_headers(await c.get(f"/chats/{chat.id}")), "HX-Request": "true"}
            files = {"images": ("source.png", image_bytes(), "image/png")}
            stale = await c.post(url, data={**form, "source_crop": "{}"}, files=files, headers=headers)
            assert stale.status_code == 400 and chat.image_draft is None
            response = await c.post(url, data=form, files=files, headers=headers)
            source = chat.image_draft_source
            assert source and response.json() == {
                "source_id": source.id,
                "draft_revision": 1,
                "width": source.width,
                "height": source.height,
            }
            assert not chat.draft_images and chat.draft_revision == 0
            files = {"images": ("other.png", image_bytes(color="blue"), "image/png")}
            conflict = await c.post(url, data=form, files=files, headers=headers)
            assert conflict.status_code == 409 and chat.image_draft_source == source
            assert list(h.state.images.directory.rglob("*.png")) == [h.state.images.path_for(source)]
        await h.close()

    asyncio.run(exercise())


@pytest.mark.parametrize("copies", [0, 2])
def test_send_rejects_an_incomplete_or_duplicated_attachment_snapshot(tmp_path: Path, copies: int) -> None:
    async def exercise() -> None:
        h = WebHarness(tmp_path)
        chat = await h.state.new_chat()
        image = h.state.images.store(image_bytes(), "draft.png")
        await h.state.inference.update_draft(chat.id, 0, "Caption", (image,))
        async with client(h) as c:
            headers = csrf_headers(await c.get(f"/chats/{chat.id}"))
            body = {
                **snapshot(chat),
                "submission_id": "incomplete",
                "content": chat.draft,
                "images": json.dumps([image.to_dict()] * copies),
            }
            response = await c.post("/chat/send", data=body, headers=headers)
            assert response.status_code == 409
        await h.close()
        assert not chat.messages and chat.draft_images == (image,) and chat.draft_revision == 1
        assert h.state.images.path_for(image).is_file()

    asyncio.run(exercise())


def test_send_submission_is_idempotent_with_original_image_snapshot(
    tmp_path: Path,
) -> None:
    async def exercise() -> None:
        configured = backend()
        configured = replace(
            configured,
            models=(
                replace(
                    configured.models[0],
                    descriptor=replace(
                        configured.models[0].descriptor,
                        capabilities=ModelCapabilities(vision=True),
                    ),
                ),
            ),
        )
        h = WebHarness(tmp_path, (configured,))
        chat = await h.state.new_chat()
        image = h.state.images.store(image_bytes(), "image.png")
        await h.state.inference.update_draft(chat.id, 0, "Caption", (image,))
        plan = Plan(hold=True)
        h.adapters[configured.id].plans.append(plan)
        async with client(h) as c:
            page = await c.get(f"/chats/{chat.id}")
            body = {
                **snapshot(chat),
                "submission_id": "same-attempt",
                "content": "Caption",
                "images": json.dumps([image.to_dict()]),
            }
            first = await c.post("/chat/send", data=body, headers=csrf_headers(page))
            assert first.status_code == 303
            await asyncio.wait_for(plan.produced.wait(), 2)
            duplicate = await c.post("/chat/send", data=body, headers=csrf_headers(page))
            assert duplicate.status_code == 303
            assert len(h.adapters[configured.id].requests) == 1
            assert len(chat.messages) == 1 and chat.messages[0].images == (image,)
            assert chat.draft == "" and chat.draft_images == ()
            plan.release.set()
            job = h.state.inference.job(chat.id)
            assert job is not None
            await job.wait()
            assert len(chat.messages) == 2
            await c.get(f"/chats/{chat.id}")
            assert len(h.adapters[configured.id].requests) == 2
            assert h.adapters[configured.id].requests[1].messages[-1].content == "Reply"
        await h.close()

    asyncio.run(exercise())


@pytest.mark.parametrize("send_only", (True, False))
def test_offline_send_saves_and_errors_never_enter_transcript(tmp_path: Path, send_only: bool) -> None:
    async def exercise() -> None:
        h = WebHarness(tmp_path)
        chat = await h.state.new_chat()
        async with client(h) as c:
            page = await c.get(f"/chats/{chat.id}")
            result = await c.post(
                "/chat/send",
                data={
                    **snapshot(chat),
                    "submission_id": "offline",
                    "content": "Saved",
                    "generate": "false" if send_only else "true",
                },
                headers=csrf_headers(page),
            )
            assert result.status_code == 303
            assert [message.content for message in chat.messages] == ["Saved"]
            session = h.state.session(chat.id)
            assert (session.latest_error is None) is send_only
            updated = await c.get(f"/chats/{chat.id}")
            assert ('data-message-id="generation-error"' in updated.text) is not send_only
            assert "generation-error" not in json.dumps(chat.to_dict())
            assert h.state.storage.load_all()[0].to_dict() == chat.to_dict()
        await h.close()

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "route",
    (
        "/chat/send",
        "/chat/stop",
        "/messages/edit",
        "/chats/new",
        "/settings/backends/new",
    ),
)
def test_mutations_enforce_access_and_csrf(tmp_path: Path, route: str) -> None:
    async def exercise() -> None:
        h = WebHarness(tmp_path)
        async with client(h) as local, client(h, "192.0.2.10") as remote:
            assert (await local.post(route)).status_code == 403
            page = await remote.get("/")
            result = await remote.post(route, headers=csrf_headers(page))
            assert result.status_code == 403
        await h.close()

    asyncio.run(exercise())


def test_remote_approved_browser_has_settings_but_cannot_administer_access(
    tmp_path: Path,
) -> None:
    async def exercise() -> None:
        h = WebHarness(tmp_path)
        device = "dvc_approvedbrowser"
        h.state.config.access.devices[device] = DeviceAccessSettings(access_allowed=True, last_ip="192.0.2.20")
        phrase = "Keep this saved phrase local"
        await h.state.set_approval_phrase(phrase)
        async with client(h) as local, client(h, "192.0.2.20") as remote:
            homepage = await local.get("/")
            assert 'data-testid="access-settings-button"' in homepage.text
            settings = await local.get("/fragments/access")
            assert settings.status_code == 200 and phrase in settings.text
            for path in ("/settings", "/backends", "/access"):
                locked = await remote.get(path)
                assert 'data-testid="access-locked-page"' in locked.text
                assert phrase not in locked.text
            remote.cookies.set(DEVICE_ID_COOKIE_NAME, device)
            page = await remote.get("/")
            assert 'data-testid="add-backend-form"' not in page.text
            assert 'data-testid="add-backend-form"' in (await remote.get("/backends")).text
            assert 'data-testid="backends-button"' in page.text
            assert 'data-testid="global-settings-button"' in page.text
            assert 'data-testid="access-settings-button"' not in page.text
            assert 'id="access-settings"' not in page.text
            assert (await remote.get("/fragments/backends")).status_code == 200
            assert phrase not in page.text
            denied_page = await remote.get("/access", headers={"X-Forwarded-For": "127.0.0.1"})
            assert denied_page.status_code == 403 and phrase not in denied_page.text
            settings = await remote.get("/fragments/access", headers={"X-Forwarded-For": "127.0.0.1"})
            assert settings.status_code == 403 and phrase not in settings.text
            headers = csrf_headers(page)
            saved = await remote.post(
                "/settings/global/prompt",
                data={"system_prompt": "Approved edit"},
                headers=headers,
            )
            assert saved.status_code == 303
            assert saved.headers["location"].startswith("/settings?")
            reopened = await remote.get(saved.headers["location"])
            assert 'data-utility-page="global"' in reopened.text
            assert "Global system prompt saved" in reopened.text
            assert "Approved edit" in reopened.text
            for path in ("/access/phrase", f"/access/devices/{device}"):
                result = await remote.post(
                    path,
                    headers={**headers, "X-Forwarded-For": "127.0.0.1"},
                    data={"approval_phrase": "forged"},
                )
                assert result.status_code == 403
            assert h.state.config.generation.system_prompt == "Approved edit"
        await h.close()

    asyncio.run(exercise())


@pytest.mark.parametrize("utility, path", [("global", "/settings"), ("backends", "/backends"), ("access", "/access")])
def test_old_utility_links_redirect_to_full_pages(tmp_path: Path, utility: str, path: str) -> None:
    async def exercise() -> None:
        h = WebHarness(tmp_path)
        try:
            chat = await h.state.new_chat()
            async with client(h) as browser:
                for source in ("/", "/chats", f"/chats/{chat.id}"):
                    response = await browser.get(f"{source}?dialog={utility}&tab=new&notice=Saved")
                    assert response.status_code == 303
                    assert response.headers["location"] == f"{path}?tab=new&notice=Saved"
                page = await browser.get(path)
                assert page.status_code == 200
                assert f'data-utility-page="{utility}"' in page.text
                assert "<h1" in page.text
                assert "<dialog" not in page.text
        finally:
            await h.close()

    asyncio.run(exercise())


def test_phrase_is_sole_enrollment_path_and_cooldown_is_per_peer(
    tmp_path: Path,
) -> None:
    async def exercise() -> None:
        h = WebHarness(tmp_path)
        await h.state.set_approval_phrase("correct phrase")
        async with client(h, "192.0.2.30") as a, client(h, "192.0.2.31") as b:
            a.cookies.set(DEVICE_ID_COOKIE_NAME, "dvc_unapproved0001")
            b.cookies.set(DEVICE_ID_COOKIE_NAME, "dvc_unapproved0002")
            page_a, page_b = await a.get("/"), await b.get("/")
            headers = csrf_headers(page_a)
            with patch("jouzetsu.web.request_access.time.monotonic", return_value=100.0):
                for _ in range(5):
                    assert (
                        await a.post(
                            "/access/current-device/pending",
                            data={"approval_phrase": "wrong"},
                            headers=headers,
                        )
                    ).status_code == 403
                assert (
                    await a.post(
                        "/access/current-device/pending",
                        data={"approval_phrase": "correct phrase"},
                        headers=headers,
                    )
                ).status_code == 429
                assert (
                    await b.post(
                        "/access/current-device/pending",
                        data={"approval_phrase": "correct phrase"},
                        headers=csrf_headers(page_b),
                    )
                ).status_code == 303
            with patch("jouzetsu.web.request_access.time.monotonic", return_value=161.0):
                assert (
                    await a.post(
                        "/access/current-device/pending",
                        data={"approval_phrase": "correct phrase"},
                        headers=headers,
                    )
                ).status_code == 303
            assert (await a.post("/access/current-device/approve", headers=headers)).status_code in {404, 405}
            assert ConfigStore.for_home(tmp_path).load().access.devices["dvc_unapproved0001"].access_allowed
        await h.close()

    asyncio.run(exercise())


def test_revocation_stops_sse_and_next_request(tmp_path: Path) -> None:
    async def exercise() -> None:
        h = WebHarness(tmp_path)
        device = "dvc_revokeexample"
        h.state.config.access.devices[device] = DeviceAccessSettings(access_allowed=True)
        broker = h.web._event_broker  # pyright: ignore[reportPrivateUsage]
        queue = broker.subscribe()
        frames = stream_events(broker, queue, lambda: h.state.config.access.devices[device].access_allowed)
        assert "event: state" in await anext(frames)
        async with client(h) as local, client(h, "192.0.2.40") as remote:
            remote.cookies.set(DEVICE_ID_COOKIE_NAME, device)
            page = await local.get("/chats")
            result = await local.post(f"/access/devices/{device}", headers=csrf_headers(page))
            assert result.status_code == 303
            assert "event: revoked" in await anext(frames)
            with pytest.raises(StopAsyncIteration):
                await anext(frames)
            assert (await remote.get("/fragments/navigation?chat_id=anything")).status_code == 403
        await h.close()

    asyncio.run(exercise())


def test_backend_management_snapshots_defaults_and_retains_missing_selection(
    tmp_path: Path,
) -> None:
    async def exercise() -> None:
        h = WebHarness(tmp_path)
        async with client(h) as c:
            page = await c.get("/chats")
            headers = csrf_headers(page)
            created = await c.post(
                "/settings/backends/new",
                data={
                    "kind": "openai_compatible",
                    "name": "Local",
                    "base_url": "http://127.0.0.1:9000/v1",
                },
                headers=headers,
            )
            assert created.status_code == 303
            configured = h.state.config.backends.backends[0]
            registered = await c.post(
                f"/settings/backends/{configured.id}/register-model",
                data={
                    "model_id": "manual",
                    "alias": "Friendly",
                    "backend_fingerprint": backend_fingerprint(configured),
                },
                headers=headers,
            )
            assert registered.status_code == 303
            saved = await c.post(
                f"/settings/backends/{configured.id}/save",
                data={
                    "backend_fingerprint": backend_fingerprint(h.state.config.backends.backend(configured.id)),
                    "name": "Local",
                    "base_url": configured.base_url,
                    "enabled": "true",
                    "concurrency_limit": "2",
                    "model": "manual",
                    "temperature": "0.2",
                    "top_p": "0.7",
                    "max_tokens": "100",
                },
                headers=headers,
            )
            assert saved.status_code == 303
            assert (
                await c.post(
                    "/settings/backends/default",
                    data={
                        "backend_id": configured.id,
                        "backend_fingerprint": backend_fingerprint(h.state.config.backends),
                    },
                    headers=headers,
                )
            ).status_code == 303
            chat = await h.state.new_chat()
            profile = chat.inference.profiles[configured.id]
            assert profile.model_id == "manual" and profile.parameters.temperature == 0.2
            assert (
                await c.post(
                    "/settings/backends/default",
                    data={
                        "backend_id": "",
                        "backend_fingerprint": backend_fingerprint(h.state.config.backends),
                    },
                    headers=headers,
                )
            ).status_code == 303
            assert (
                await c.post(
                    f"/settings/backends/{configured.id}/remove",
                    headers=headers,
                    data={"backend_fingerprint": backend_fingerprint(h.state.config.backends.backend(configured.id))},
                )
            ).status_code == 303
            assert chat.inference.profiles[configured.id] == profile
            missing = await c.get(f"/chats/{chat.id}")
            assert "Missing backend" in missing.text and "manual" in missing.text
        await h.close()

    asyncio.run(exercise())


def test_viewer_delete_requires_the_exact_saved_occurrence_and_preserves_prompt(tmp_path: Path) -> None:
    async def exercise() -> None:
        config = backend()
        h = WebHarness(tmp_path, (config,))
        state = h.state
        image = state.images.store(image_bytes(), "original.png")
        paths = (state.images.path_for(image), state.images.path_for(image, thumbnail=True))
        message = Message(
            role="assistant",
            content="A field of flowers",
            images=(image, replace(image, name="duplicate.png")),
            attributions=(GenerationAttribution(ModelRef(new_backend_id(), "Ink"), "Studio", "Ink"),),
            image_generation=ImageGeneration((), 3.5),
        )
        chat = await state.inference.create_chat(Chat(messages=[message]))
        url = f"/messages/{message.id}/images/1/{image.id}/delete"
        async with client(h) as c:
            headers = csrf_headers(await c.get(f"/chats/{chat.id}"))
            before = snapshot(chat)
            assert (await c.post(url, data=before)).status_code == 403
            for invalid in (url.replace(image.id, "f" * 64), url.replace("/1/", "/-1/"), url.replace("/1/", "/2/")):
                assert (await c.post(invalid, data=before, headers=headers)).status_code == 400
            with patch.object(state.storage, "save_records", side_effect=OSError("disk full")):
                assert (await c.post(url, data=before, headers=headers)).status_code == 400
            assert chat.messages == [message] and snapshot(chat) == before
            assert all(path.exists() for path in paths)

            shared = await c.post(url, data=before, headers=headers)
            assert shared.status_code == 303 and "shared+file" in shared.headers["location"]
            remaining = chat.messages[0]
            assert remaining.images == (image,) and remaining.image_generation == message.image_generation
            assert all(path.exists() for path in paths)
            last = url.replace("/1/", "/0/")
            assert (await c.post(last, data=before, headers=headers)).status_code == 409
            deleted = await c.post(last, data=snapshot(chat), headers=headers)
            assert deleted.status_code == 303 and "deleted+from+disk" in deleted.headers["location"]
            assert not any(path.exists() for path in paths)
            assert (await c.get(f"/images/{image.id}")).status_code == 404
        await h.close()
        saved = state.storage.load_all()[0]
        prompt = saved.messages[0]
        assert prompt.id == message.id and prompt.role == "assistant" and prompt.content == message.content
        assert not prompt.images and not prompt.attributions and prompt.image_generation is None
        request = prepare_job(saved, GenerationMode.REPLY, config, state.config.generation).request
        assert any(item.role == "assistant" and item.content == message.content for item in request.messages)

    asyncio.run(exercise())


@pytest.mark.parametrize(("caption", "disk_failure"), [("", False), ("My caption", False), ("", True)])
def test_viewer_delete_preserves_captions_and_reports_disk_failures(
    tmp_path: Path, caption: str, disk_failure: bool
) -> None:
    async def exercise() -> None:
        h = WebHarness(tmp_path)
        image = h.state.images.store(image_bytes(), "upload.png")
        message = Message(content=caption, images=(image,))
        chat = await h.state.inference.create_chat(Chat(messages=[message]))
        async with client(h) as c:
            headers = csrf_headers(await c.get(f"/chats/{chat.id}"))
            url = f"/messages/{message.id}/images/0/{image.id}/delete"
            failure = patch.object(h.state.images, "remove", side_effect=PermissionError)
            with failure if disk_failure else nullcontext():
                result = await c.post(url, data=snapshot(chat), headers=headers)
            assert result.status_code == 303
            assert ("disk+cleanup+failed" in result.headers["location"]) == disk_failure
        await h.close()
        assert [item.content for item in chat.messages] == ([caption] if caption else [])
        assert h.state.storage.load_all() == [chat] and not chat.has_images
        assert h.state.images.path_for(image).exists() == disk_failure

    asyncio.run(exercise())


def test_deletion_during_download_keeps_the_file_until_the_response_finishes(tmp_path: Path) -> None:
    async def exercise() -> None:
        h = WebHarness(tmp_path)
        data = image_bytes()
        image = h.state.images.store(data, "download.png")
        message = Message(images=(image,))
        chat = await h.state.inference.create_chat(Chat(messages=[message]))
        original = FileResponse.__call__
        started, release = asyncio.Event(), asyncio.Event()

        async def delayed(response: FileResponse, scope: Scope, receive: Receive, send: Send) -> None:
            started.set()
            await release.wait()
            await original(response, scope, receive, send)

        async with client(h) as c:
            with patch.object(FileResponse, "__call__", delayed):
                request = asyncio.create_task(c.get(f"/images/{image.id}?download=1"))
                await asyncio.wait_for(started.wait(), 2)
                try:
                    await h.state.inference.delete_message_image(chat.id, chat.revision, message.id, 0, image.id)
                finally:
                    release.set()
                assert (await request).content == data
        await h.close()
        assert not h.state.images.path_for(image).exists()
        assert not h.state.images.path_for(image, thumbnail=True).exists()

    asyncio.run(exercise())


def test_preview_repair_preserves_original_and_missing_original_keeps_reference(
    tmp_path: Path,
) -> None:
    async def exercise() -> None:
        h = WebHarness(tmp_path)
        chat = await h.state.new_chat()
        original = image_bytes()
        image = h.state.images.store(original, "retained.png")
        await h.state.inference.update_draft(chat.id, 0, "Caption", (image,))
        preview = h.state.images.path_for(image, thumbnail=True)
        preview.write_bytes(b"damaged preview")
        async with client(h) as c:
            response = await c.get(f"/images/{image.id}?thumbnail=1")
            assert response.status_code == 200
            assert preview.read_bytes() != b"damaged preview"
            assert h.state.images.path_for(image).read_bytes() == original
            h.state.images.path_for(image).unlink()
            assert (await c.get(f"/images/{image.id}?thumbnail=1")).status_code == 404
            assert chat.draft_images == (image,)
        await h.close()
        assert h.state.storage.load_all()[0].draft_images == (image,)

    asyncio.run(exercise())


def test_deferred_draft_disk_failure_is_visible_and_retry_uses_latest_draft(
    tmp_path: Path,
) -> None:
    async def exercise() -> None:
        h = WebHarness(tmp_path)
        chat = await h.state.new_chat()
        await h.state.inference.update_draft(chat.id, 0, "Retain me")
        with (
            patch.object(
                h.state.storage,
                "save_records",
                side_effect=OSError("controlled disk failure"),
            ),
            pytest.raises(OSError),
        ):
            await h.state.persistence.flush_chats()
        async with client(h) as c:
            page = await c.get(f"/chats/{chat.id}")
            assert 'data-testid="retry-draft-save"' in page.text
            result = await c.post(
                "/chat/retry-draft-save",
                data=snapshot(chat),
                headers=csrf_headers(page),
            )
            assert result.status_code == 303
            assert h.state.storage.load_all()[0].draft == "Retain me"
            assert h.state.persistence.chat_write_error is None
        await h.close()

    asyncio.run(exercise())


def test_pending_registration_limit_cannot_block_valid_phrase_enrollment(
    tmp_path: Path,
) -> None:
    async def exercise() -> None:
        h = WebHarness(tmp_path)
        await h.state.set_approval_phrase("enroll despite pending spam")
        h.state.config.access.devices.update({f"dvc_pending{i:08d}": DeviceAccessSettings() for i in range(64)})
        async with client(h, "192.0.2.60") as c:
            c.cookies.set(DEVICE_ID_COOKIE_NAME, "dvc_legitimate001")
            page = await c.get("/")
            assert "dvc_legitimate001" not in h.state.config.access.devices
            result = await c.post(
                "/access/current-device/pending",
                data={"approval_phrase": "enroll despite pending spam"},
                headers=csrf_headers(page),
            )
            assert result.status_code == 303
            assert h.state.config.access.devices["dvc_legitimate001"].access_allowed
        await h.close()

    asyncio.run(exercise())


@pytest.mark.parametrize("current", ("stream", "characters", "status", "backends"))
def test_coalescing_cannot_drop_draft_refresh_during_generation(tmp_path: Path, current: str) -> None:
    from jouzetsu.events import StateChangeKind

    async def exercise() -> None:
        h = WebHarness(tmp_path)
        broker = h.web._event_broker  # pyright: ignore[reportPrivateUsage]
        queue = broker.subscribe()
        await broker._on_state_change(StateChangeKind.DRAFT)  # pyright: ignore[reportPrivateUsage]
        await broker._on_state_change(StateChangeKind(current))  # pyright: ignore[reportPrivateUsage]
        assert queue.get_nowait().kind is StateChangeKind.DRAFT
        await h.close()

    asyncio.run(exercise())


def test_isolated_documents_are_visible_without_changing_their_files(
    tmp_path: Path,
) -> None:
    async def exercise() -> None:
        h = WebHarness(tmp_path)
        chat = await h.state.new_chat()
        await h.close()
        damaged_chat = h.state.storage.directory / "broken.json"
        damaged_character = h.state.character_storage.directory / "broken.json"
        for path in (damaged_chat, damaged_character):
            path.write_bytes(b"{damaged JSON")
        h = WebHarness(tmp_path)
        assert h.state.storage.isolated_count == 1
        assert h.state.character_storage.isolated_count == 1
        async with client(h) as c:
            for url in ("/", f"/chats/{chat.id}", "/characters"):
                page = await c.get(url)
                assert page.status_code == 200
                assert 'data-storage-warning="true"' in page.text
                assert "1 chat files, 1 character files" in page.text
            page = await c.get(f"/chats/{chat.id}")
            deleted = await c.post(
                f"/chats/{chat.id}/delete",
                data=snapshot(h.state.chats[0]),
                headers=csrf_headers(page),
            )
            assert deleted.status_code == 303
            empty = await c.get("/chats")
            assert 'data-storage-warning="true"' in empty.text
        await h.close()
        for path in (damaged_chat, damaged_character):
            assert path.read_bytes() == b"{damaged JSON"

    asyncio.run(exercise())


@pytest.mark.parametrize("action", ("save", "alias", "register-model", "remove", "default", "default-model"))
def test_backend_forms_reject_stale_rendered_fingerprints(tmp_path: Path, action: str) -> None:
    async def exercise() -> None:
        configured = backend()
        h = WebHarness(tmp_path, (configured,))
        token = backend_fingerprint(h.state.config.backends if action == "default" else configured)
        async with client(h) as c:
            page = await c.get("/backends")
            assert token in page.text
            await h.state.inference.update_backend(replace(configured, name="Newer configuration"))
            saved = h.state.config.config_file.read_bytes()
            queue = h.web._event_broker.subscribe()  # pyright: ignore[reportPrivateUsage]
            path = (
                "/settings/backends/default" if action == "default" else f"/settings/backends/{configured.id}/{action}"
            )
            result = await c.post(
                path,
                headers=csrf_headers(page),
                data={
                    "backend_fingerprint": token,
                    "backend_id": configured.id,
                    "model_id": configured.models[0].descriptor.key,
                    "alias": "Rejected alias",
                    "name": "Rejected name",
                    "base_url": configured.base_url,
                    "enabled": "true",
                    "concurrency_limit": "1",
                    "model": "",
                    "temperature": "0.5",
                    "top_p": "0.9",
                    "max_tokens": "100",
                },
            )
            assert result.status_code == 409
            assert "changed elsewhere" in result.text
            assert h.state.config.config_file.read_bytes() == saved
            assert h.state.config.backends.backend(configured.id).name == "Newer configuration"
            assert queue.empty()
        await h.close()

    asyncio.run(exercise())


def test_backend_fingerprint_is_checked_under_the_configuration_lock(
    tmp_path: Path,
) -> None:
    async def exercise() -> None:
        configured = backend()
        h = WebHarness(tmp_path, (configured,))
        token = backend_fingerprint(configured)
        results = await asyncio.gather(
            *(
                h.state.inference.update_backend(replace(configured, name=name), expected_fingerprint=token)
                for name in ("First", "Second")
            ),
            return_exceptions=True,
        )
        assert results[0] is None
        assert isinstance(results[1], RevisionConflict)
        assert h.state.config.backends.backend(configured.id).name == "First"
        loaded = ConfigStore.for_paths(h.state.config.paths).load()
        assert loaded.backends.backend(configured.id).name == "First"
        await h.close()

    asyncio.run(exercise())


@pytest.mark.parametrize("action", ["load", "unload"])
@pytest.mark.parametrize("changed_setting", ["url", "defaults"])
def test_model_management_rejects_stale_forms(
    tmp_path: Path, action: Literal["load", "unload"], changed_setting: Literal["url", "defaults"]
) -> None:
    async def exercise() -> None:
        configured = backend(native=True)
        h = WebHarness(tmp_path, (configured,))
        original_adapter = h.adapters[configured.id]
        original_adapter.loaded = True
        await h.state.inference.refresh_backend(configured.id)
        configured = h.state.config.backends.backend(configured.id)
        token = backend_fingerprint(configured)
        async with client(h) as c:
            page = await c.get("/backends")
            assert token in page.text
            changed = (
                replace(configured, base_url="http://other.example/v1")
                if changed_setting == "url"
                else replace(configured, defaults=replace(configured.defaults, parameters=SamplingParameters(0.3)))
            )
            await h.state.inference.update_backend(changed)
            current_adapter = h.adapters[configured.id]
            current_adapter.loaded = True
            discoveries = (original_adapter.discoveries, current_adapter.discoveries)
            saved = h.state.config.config_file.read_bytes()
            result = await c.post(
                f"/settings/backends/{configured.id}/{action}",
                headers=csrf_headers(page),
                data={"backend_fingerprint": token, "model_id": "model"},
            )
            assert result.status_code == 409
            assert "changed elsewhere" in result.text
            assert h.state.config.config_file.read_bytes() == saved
            assert (original_adapter.discoveries, current_adapter.discoveries) == discoveries
            for adapter in (original_adapter, current_adapter):
                assert not adapter.loads and not adapter.unloads
            fresh = await c.post(
                f"/settings/backends/{configured.id}/{action}",
                headers=csrf_headers(page),
                data={"backend_fingerprint": backend_fingerprint(changed), "model_id": "model"},
            )
            assert fresh.status_code == 303
            assert current_adapter.loads == (["model"] if action == "load" else [])
            assert current_adapter.unloads == (["instance"] if action == "unload" else [])
        await h.close()

    asyncio.run(exercise())


def test_chats_workspace_uses_browser_cookie_and_recovers_deleted_selection(
    tmp_path: Path,
) -> None:
    async def exercise() -> None:
        h = WebHarness(tmp_path)
        first, second = await h.state.new_chat(), await h.state.new_chat()
        async with client(h) as a, client(h) as b:
            a.cookies.set(LAST_CHAT_COOKIE_NAME, first.id)
            b.cookies.set(LAST_CHAT_COOKIE_NAME, second.id)
            for _ in range(2):
                assert (await a.get("/chats")).headers["location"] == f"/chats/{first.id}"
                assert (await b.get("/chats")).headers["location"] == f"/chats/{second.id}"
            await h.state.inference.delete_chat(second.id, second.revision)
            assert (await b.get("/chats")).headers["location"] == f"/chats/{first.id}"
            a.cookies.set(LAST_CHAT_COOKIE_NAME, "missing-or-invalid")
            assert (await a.get("/chats")).headers["location"] == f"/chats/{first.id}"
            await h.state.inference.delete_chat(first.id, first.revision)
            assert (await a.get("/chats")).status_code == 200
            assert "active_chat_id" not in json.dumps(encode_config(h.state.config))
        await h.close()

    asyncio.run(exercise())


def test_composer_fragment_excludes_transcript_and_checks_access(
    tmp_path: Path,
) -> None:
    async def exercise() -> None:
        h = WebHarness(tmp_path)
        chat = await h.state.new_chat()
        await h.state.inference.send_message(chat.id, 0, "one", "Transcript sentinel", generate=False)
        await h.state.inference.update_draft(chat.id, 0, "Shared draft")
        async with client(h) as c, client(h, "192.0.2.80") as remote:
            url = f"/fragments/chat/composer?chat_id={chat.id}"
            page = await c.get(url, headers={"HX-Request": "true"})
            assert page.status_code == 200
            assert "Shared draft" in page.text and "Transcript sentinel" not in page.text
            assert 'data-revision="1"' in page.text and 'data-draft-revision="1"' in page.text
            assert (await remote.get(url)).status_code == 403
            assert (await c.get("/fragments/chat/composer?chat_id=missing")).status_code == 404
        await h.close()

    asyncio.run(exercise())
