"""Real-file failure injection through the sole Gate 3 mutation owner."""

from __future__ import annotations

import asyncio
from pathlib import Path
from threading import Event
from unittest.mock import patch

import pytest
from app_support import WebHarness
from image_support import image_bytes
from inference_support import backend

from jouzetsu.atomic_write import atomic_write_bytes
from jouzetsu.config import ConfigStore
from jouzetsu.events import StateChangeKind
from jouzetsu.image_storage import ImageCleanup
from jouzetsu.inference import RevisionConflict
from jouzetsu.models import CharacterName, Chat, Message


def test_title_edit_does_not_scan_image_references(tmp_path: Path) -> None:
    async def scenario() -> None:
        h = WebHarness(tmp_path)
        runtime = h.state.inference
        image = h.state.images.store(image_bytes(), "saved.png")
        chat = await runtime.create_chat(Chat(messages=[Message(images=(image,))]))
        with patch.object(Chat, "image_attachments", side_effect=AssertionError("unexpected image scan")):
            await runtime.edit_chat(chat.id, chat.revision, lambda candidate: candidate.set_manual_title("Title"))
        assert chat.title == "Title"
        await h.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("trash_fork", [False, True])
def test_images_survive_forks_trash_and_drafts_until_the_last_reference(tmp_path: Path, trash_fork: bool) -> None:
    async def scenario() -> None:
        h = WebHarness(tmp_path)
        state = h.state
        runtime = state.inference
        image = state.images.store(image_bytes(), "shared.png")
        paths = (state.images.path_for(image), state.images.path_for(image, thumbnail=True))
        chat = await runtime.create_chat(Chat(messages=[Message(images=(image,))]))
        fork = await runtime.fork_chat(chat.id, chat.revision, chat.messages[0].id)
        await runtime.edit_chat(chat.id, chat.revision, lambda candidate: candidate.messages.clear())
        assert all(path.exists() for path in paths)
        await runtime.update_draft(chat.id, 0, "A caption", (image,))
        await runtime.flush_drafts()
        if trash_fork:
            await runtime.delete_chat(fork.id, fork.revision)
        else:
            await runtime.edit_chat(fork.id, fork.revision, lambda candidate: candidate.messages.clear())
        assert all(path.exists() for path in paths)
        with patch.object(state.storage, "save_records", side_effect=OSError("full")), pytest.raises(OSError):
            await runtime.update_draft(chat.id, 1, "A caption")
        assert chat.draft_images == (image,) and all(path.exists() for path in paths)
        await runtime.update_draft(chat.id, 1, "A caption")
        assert all(path.exists() == trash_fork for path in paths)
        with pytest.raises(RevisionConflict):
            await runtime.send_message(
                chat.id, chat.revision, "stale", "A caption", images=(image,), expected_draft_revision=1
            )
        await h.close()

    asyncio.run(scenario())


def test_pending_upload_protects_a_shared_file_and_releases_it_on_failure(tmp_path: Path) -> None:
    async def scenario() -> None:
        h = WebHarness(tmp_path)
        state = h.state
        image = state.images.store(image_bytes(), "first.png")
        chat = await state.inference.create_chat(Chat(messages=[Message(images=(image,))]))
        with pytest.raises(ValueError, match="invalid"):
            async with state.images.batch() as store:
                staged = await store(image_bytes(), "second.png")
                await state.inference.edit_chat(chat.id, chat.revision, lambda candidate: candidate.messages.clear())
                assert state.images.path_for(staged).exists()
                _ = await store(b"damaged", "third.png")
        assert not state.images.path_for(image).exists()
        assert not state.images.path_for(image, thumbnail=True).exists()
        await h.close()

    asyncio.run(scenario())


def test_preview_write_failure_does_not_leave_an_unowned_original(tmp_path: Path) -> None:
    def fail_preview(path: Path, data: bytes) -> None:
        if path.name.endswith(".preview.jpg"):
            raise OSError("no space for preview")
        atomic_write_bytes(path, data)

    async def scenario() -> None:
        h = WebHarness(tmp_path)
        images = h.state.images
        with patch("jouzetsu.image_storage.atomic_write_bytes", side_effect=fail_preview), pytest.raises(OSError):
            async with images.batch() as store:
                _ = await store(image_bytes(), "partial.png")
        assert not list(images.directory.iterdir())
        await h.close()

    asyncio.run(scenario())


def test_malformed_archive_cannot_turn_a_committed_edit_into_a_rejection(tmp_path: Path) -> None:
    async def scenario() -> None:
        h = WebHarness(tmp_path)
        state = h.state
        image = state.images.store(image_bytes(), "shared.png")
        chat = await state.inference.create_chat(Chat(messages=[Message(images=(image,))]))
        path = state.storage.trash_directory / "broken.json"
        path.write_text(f'["{image.id}"]', encoding="utf-8")
        with patch("jouzetsu.storage.decode_chat", side_effect=RecursionError):
            result = await state.inference.delete_message_image(
                chat.id, chat.revision, chat.messages[0].id, 0, image.id
            )
        assert result is ImageCleanup.RETAINED
        assert not chat.messages and state.images.path_for(image).exists()
        await h.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("operation", ("create", "fork", "delete", "last_delete", "edit", "send"))
def test_rejected_committed_command_never_publishes_or_replays(tmp_path: Path, operation: str) -> None:
    async def scenario() -> None:
        h = WebHarness(tmp_path)
        chat = await h.state.new_chat()
        if operation != "last_delete":
            await h.state.new_chat()
        await h.state.inference.send_message(chat.id, 0, "original", "Original", generate=False)
        snapshot = chat.to_dict()
        ids = {item.id for item in h.state.chats}
        events: list[StateChangeKind] = []

        async def changed(kind: StateChangeKind) -> None:
            events.append(kind)

        h.state.add_listener(changed)

        async def command() -> None:
            runtime = h.state.inference
            if operation == "create":
                await runtime.create_chat()
            elif operation == "fork":
                await runtime.fork_chat(chat.id, chat.revision, chat.messages[0].id)
            elif operation in {"delete", "last_delete"}:
                await runtime.delete_chat(chat.id, chat.revision)
            elif operation == "edit":
                await runtime.edit_chat(
                    chat.id,
                    chat.revision,
                    lambda candidate: candidate.set_manual_title("Rejected"),
                )
            else:
                await runtime.send_message(chat.id, chat.revision, "rejected", "Rejected", generate=False)

        method = "delete" if operation in {"delete", "last_delete"} else "save_records"
        with (
            patch.object(h.state.storage, method, side_effect=OSError("injected failure")),
            pytest.raises(OSError),
        ):
            await command()
        assert not events
        assert chat.to_dict() == snapshot
        assert {item.id for item in h.state.chats} == ids
        assert {item.id for item in h.state.storage.load_all()} == ids
        await h.state.inference.edit_chat(
            chat.id,
            chat.revision,
            lambda candidate: candidate.set_manual_title("Valid"),
        )
        await h.state.persistence.flush_chats()
        reloaded = next(item for item in h.state.storage.load_all() if item.id == chat.id)
        assert reloaded.title == "Valid"
        assert [message.content for message in reloaded.messages] == ["Original"]
        await h.close()

    asyncio.run(scenario())


def test_chat_creation_and_deletion_do_not_write_configuration(tmp_path: Path) -> None:
    async def scenario() -> None:
        h = WebHarness(tmp_path)
        with patch.object(ConfigStore, "save", side_effect=OSError("config unavailable")):
            chat = await h.state.new_chat()
            await h.state.inference.delete_chat(chat.id, chat.revision)
        assert not h.state.chats
        assert not h.state.storage.load_all()
        assert list(h.state.storage.trash_directory.glob("*.json"))
        await h.close()

    asyncio.run(scenario())


def test_pending_draft_cannot_overwrite_a_commit_or_replay_failed_edit(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        h = WebHarness(tmp_path)
        chat = await h.state.new_chat()
        runtime = h.state.inference
        await runtime.update_draft(chat.id, 0, "Draft")
        with (
            patch.object(h.state.storage, "save_records", side_effect=OSError("failed")),
            pytest.raises(OSError),
        ):
            await runtime.edit_chat(chat.id, 0, lambda candidate: candidate.set_manual_title("Rejected"))
        await runtime.edit_chat(chat.id, 0, lambda candidate: candidate.set_manual_title("Accepted"))
        await h.state.persistence.flush_chats()
        assert h.state.storage.load_all()[0].to_dict() == chat.to_dict()
        assert chat.title == "Accepted" and chat.draft == "Draft"
        await h.close()

    asyncio.run(scenario())


def test_slow_write_keeps_event_loop_responsive_and_stale_edit_fails(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        h = WebHarness(tmp_path)
        chat = await h.state.new_chat()
        entered, release = Event(), Event()
        save = h.state.storage.save_records

        def delayed(records: object, **kwargs: object) -> None:
            entered.set()
            assert release.wait(3)
            save(records, **kwargs)  # pyright: ignore[reportArgumentType]

        with patch.object(h.state.storage, "save_records", delayed):
            first = asyncio.create_task(
                h.state.inference.edit_chat(chat.id, 0, lambda candidate: candidate.set_manual_title("First"))
            )
            assert await asyncio.to_thread(entered.wait, 3)
            second = asyncio.create_task(
                h.state.inference.edit_chat(chat.id, 0, lambda candidate: candidate.set_manual_title("Stale"))
            )
            await asyncio.sleep(0)
            assert chat.title == "New chat"
            release.set()
            await first
            with pytest.raises(RevisionConflict):
                await second
        assert h.state.storage.load_all()[0].title == "First"
        await h.close()

    asyncio.run(scenario())


def test_config_candidates_share_one_lock_and_preserve_backend_changes(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        h = WebHarness(tmp_path)
        added = backend()
        await asyncio.gather(
            h.state.set_global_system_prompt("Changed"),
            h.state.inference.update_backend(added),
        )
        saved = ConfigStore.for_home(tmp_path).load()
        assert saved.generation.system_prompt == "Changed"
        assert saved.backends.backend(added.id) == added
        with (
            patch.object(ConfigStore, "save", side_effect=OSError("failed")),
            pytest.raises(OSError),
        ):
            await h.state.set_global_system_prompt("Rejected")
        assert h.state.config.generation.system_prompt == "Changed"
        await h.state.set_approval_phrase("accepted")
        assert ConfigStore.for_home(tmp_path).load().generation.system_prompt == "Changed"
        await h.close()

    asyncio.run(scenario())


def test_character_failure_preserves_library_and_emits_no_success(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        h = WebHarness(tmp_path)
        original = await h.state.new_character()
        events: list[StateChangeKind] = []

        async def changed(kind: StateChangeKind) -> None:
            events.append(kind)

        h.state.add_listener(changed)
        with (
            patch.object(h.state.character_storage, "save", side_effect=OSError("failed")),
            pytest.raises(OSError),
        ):
            await h.state.update_character(
                original.id,
                expected_revision=original.revision,
                name=CharacterName("Rejected"),
                fields=[],
            )
        assert h.state.character(original.id) is original
        assert not events
        assert h.state.character_storage.load_all()[0].to_dict() == original.to_dict()
        await h.close()

    asyncio.run(scenario())
