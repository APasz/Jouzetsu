"""Current schemas reject malformed data; only historical documents migrate."""

from __future__ import annotations

import copy
import json
import re
import uuid
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import cast
from unittest.mock import patch

import pytest
from json_support import JsonPath, set_json_path

from jouzetsu.backend_models import (
    BackendId,
    ChatInferenceSettings,
    GenerationAttribution,
    GenerationProfile,
    ModelRef,
)
from jouzetsu.character_codec import (
    decode_character,
    decode_character_field,
    decode_character_name,
    decode_character_presets,
    encode_character,
)
from jouzetsu.character_storage import CharacterStorage
from jouzetsu.chat_codec import (
    decode_character_binding,
    decode_chat,
    decode_image_attachment,
    decode_message,
    encode_chat,
)
from jouzetsu.document_migrations import migrate_chat
from jouzetsu.image_generation import ImageGeneration, ImageSetting
from jouzetsu.json_codec import FutureSchemaVersionError, JsonValidationError
from jouzetsu.models import (
    CHARACTER_SCHEMA_VERSION,
    CHAT_SCHEMA_VERSION,
    AspectRatio,
    Character,
    CharacterChatBinding,
    CharacterField,
    CharacterJSON,
    CharacterName,
    CharacterPresetSelection,
    Chat,
    ChatJSON,
    ChatPromptMode,
    ImageAttachment,
    ImageCrop,
    ImageDraft,
    ImageMediaType,
    Message,
    MessageJSON,
)
from jouzetsu.storage import ChatStorage
from jouzetsu.submissions import Submission

_BACKEND_ID = BackendId("be_" + "a" * 32)


def _chat() -> Chat:
    image = ImageAttachment("a" * 64, "原稿.png", ImageMediaType.PNG, 40, 30, 120)
    return Chat(
        title="会話",
        system_prompt="Be concise.\nKeep Unicode: café.",
        draft="Next question",
        draft_images=(image,),
        image_draft=ImageDraft(ModelRef(_BACKEND_ID, "Sketch: ink"), "\n雪景色  ", 2),
        character_cast=(CharacterChatBinding("mira", "Mira Ash", 2),),
        prompt_mode=ChatPromptMode.STORY,
        messages=[
            Message(id="user123", content="Question", images=(image,)),
            Message(
                role="assistant",
                content="答え 🚀",
                reasoning="Trace",
                attributions=(GenerationAttribution(ModelRef(_BACKEND_ID, "model"), "Local", "Model"),),
            ),
        ],
        inference=ChatInferenceSettings(_BACKEND_ID, {_BACKEND_ID: GenerationProfile("model")}),
        revision=4,
        draft_revision=7,
        submissions=(Submission("send123", "user123", "b" * 64),),
    )


def _character() -> Character:
    return Character(
        name_parts=CharacterName("Mary Jane", "van Helsing"),
        fields=[CharacterField(label="Role", kind="long_text", value="Pilot\nNavigator")],
        presets=CharacterPresetSelection("builtin:humanoid", ("builtin:voice",)),
    )


def test_current_documents_round_trip_without_changing_the_input() -> None:
    chat = _chat()
    character = _character()
    for document, decode, expected in (
        (encode_chat(chat), decode_chat, chat),
        (encode_character(character), decode_character, character),
    ):
        original = copy.deepcopy(document)
        for ensure_ascii in (False, True):
            assert decode(json.loads(json.dumps(document, ensure_ascii=ensure_ascii, allow_nan=False))) == expected
        assert decode(document) == expected
        assert document == original


@pytest.mark.parametrize(
    "path,value",
    [
        (("id",), 123),
        (("title",), ["invalid", "text"]),
        (("system_prompt",), 123),
        (("system_prompt",), "\ud800"),
        (("draft",), None),
        (("title_source",), True),
        (("prompt_mode",), " story "),
        (("prompt_mode",), None),
        (("postprocess_british_spellings",), 1),
        (("save_reasoning",), None),
        (("created_at",), "123.5"),
        (("updated_at",), float("inf")),
        (("updated_at",), True),
        (("revision",), True),
        (("draft_revision",), 1.5),
        (("image_draft", "revision"), True),
        (("image_draft", "prompt"), None),
        (("image_draft", "parameters"), {"seed": 0}),
        (("image_draft", "parameters"), {"\ud800": "4"}),
        (("image_draft", "locked_ratio"), False),
        (("image_draft", "locked_ratio"), "16:0"),
        (("image_draft", "locked_ratio"), "1.5"),
        (("image_draft", "locked_ratio"), f"{2**53}:1"),
        (("image_draft", "model_id"), []),
        (("image_draft", "backend_id"), 1),
        (("image_draft", "unexpected"), 1),
        (("unexpected",), "must not disappear"),
        (("messages",), {}),
        (("messages", 0, "id"), 123),
        (("messages", 0, "role"), "tool"),
        (("messages", 0, "content"), ["invalid", "text"]),
        (("messages", 0, "content"), "text\udfff"),
        (("messages", 0, "reasoning"), False),
        (("messages", 0, "created_at"), "123.5"),
        (("messages", 0, "images"), {}),
        (("messages", 0, "image_generation"), {"settings": [], "duration_seconds": True}),
        (("messages", 0, "images", 0, "width"), True),
        (("messages", 0, "images", 0, "media_type"), "image/gif"),
        (("messages", 0, "images", 0, "unexpected"), 1),
        (("messages", 0, "images", 0, "name"), "\udfff.png"),
        (("messages", 0, "unexpected"), 1),
        (("messages", 1, "attributions", 0, "model_name"), 123),
        (("messages", 1, "attributions", 0, "unexpected"), 1),
        (("draft_images", 0, "height"), "30"),
        (("character_cast", 0, "revision"), False),
        (("character_cast", 0, "name"), None),
        (("character_cast", 0, "unexpected"), 1),
        (("inference", "selected_backend_id"), 123),
        (("inference", "profiles", _BACKEND_ID, "parameters", "temperature"), "0.5"),
        (("submissions", 0, "message_id"), 123),
        (("submissions", 0, "unexpected"), 1),
        (("character",), None),
        (("model",), "retired"),
        (("sampling_overrides",), {}),
    ],
)
def test_current_chat_rejects_invalid_fields_at_their_json_path(path: JsonPath, value: object) -> None:
    document: dict[str, object] = dict(encode_chat(_chat()))
    set_json_path(document, path, value)
    expected_path = "chat" + "".join(f"[{key}]" if isinstance(key, int) else f".{key}" for key in path)
    with pytest.raises(JsonValidationError, match=re.escape(expected_path)):
        decode_chat(document)


@pytest.mark.parametrize(
    "path,value",
    [
        (("id",), 123),
        (("name",), "Legacy display name"),
        (("name", "given"), 123),
        (("name", "family"), None),
        (("name", "family"), "\ud800"),
        (("name", "unexpected"), 1),
        (("is_draft",), 1),
        (("revision",), True),
        (("created_at",), "123.5"),
        (("updated_at",), float("nan")),
        (("fields", 0, "label"), None),
        (("fields", 0, "kind"), 123),
        (("fields", 0, "kind"), "unknown"),
        (("fields", 0, "value"), ["invalid"]),
        (("fields", 0, "value"), "\udfff"),
        (("fields", 0, "unexpected"), 1),
        (("presets", "base"), None),
        (("presets", "extras", 0), 1),
        (("presets", "unexpected"), 1),
        (("unexpected",), 1),
    ],
)
def test_current_character_rejects_invalid_fields_at_their_json_path(path: JsonPath, value: object) -> None:
    document: dict[str, object] = dict(encode_character(_character()))
    set_json_path(document, path, value)
    expected_path = "character" + "".join(f"[{key}]" if isinstance(key, int) else f".{key}" for key in path)
    with pytest.raises(JsonValidationError, match=re.escape(expected_path)):
        decode_character(document)


@pytest.mark.parametrize("field", sorted(ChatJSON.__required_keys__ - {"schema_version"}))
def test_current_chat_requires_its_fields(field: str) -> None:
    document: dict[str, object] = dict(encode_chat(_chat()))
    del document[field]
    with pytest.raises(JsonValidationError, match=re.escape(f"chat.{field}")):
        decode_chat(document)


@pytest.mark.parametrize("field", sorted(CharacterJSON.__required_keys__ - {"schema_version", "presets"}))
def test_current_character_requires_its_fields(field: str) -> None:
    document: dict[str, object] = dict(encode_character(_character()))
    del document[field]
    with pytest.raises(JsonValidationError, match=re.escape(f"character.{field}")):
        decode_character(document)


@pytest.mark.parametrize(
    "decode,document",
    [
        (decode_message, Message().to_dict()),
        (decode_character_binding, CharacterChatBinding("mira", "Mira", 1).to_dict()),
        (decode_image_attachment, ImageAttachment("a" * 64, "image.png", ImageMediaType.PNG, 10, 20, 30).to_dict()),
        (decode_character_name, CharacterName("Mira").to_dict()),
        (decode_character_field, CharacterField(label="Role").to_dict()),
        (decode_character_presets, CharacterPresetSelection().to_dict()),
    ],
)
def test_current_components_require_every_field(
    decode: Callable[[object], object], document: dict[str, object]
) -> None:
    for field in document:
        incomplete = {key: value for key, value in document.items() if key != field}
        with pytest.raises(JsonValidationError, match=re.escape(f".{field}: is required")):
            decode(incomplete)
    non_string_key: dict[object, object] = {**document, 1: "unexpected"}
    with pytest.raises(JsonValidationError, match="must use string keys"):
        decode(non_string_key)


@pytest.mark.parametrize(
    "path,value,reason",
    [
        (("id",), " ", "id must be alphanumeric"),
        (("title",), " ", "title cannot be empty"),
        (("revision",), -1, "revisions must be nonnegative"),
        (("character_cast", 0, "revision"), 0, "revision must be positive"),
        (("messages", 0, "id"), " ", "id cannot be empty"),
        (("messages", 0, "images", 0, "width"), 0, "width must be positive"),
        (("messages", 0, "reasoning"), "Cannot attach to user", "only assistant messages"),
        (
            ("messages", 1, "images"),
            [ImageAttachment("a" * 64, "image.png", ImageMediaType.PNG, 1, 1, 1).to_dict()],
            "only user",
        ),
        (("submissions", 0, "fingerprint"), "bad", "invalid submission fingerprint"),
    ],
)
def test_chat_codec_preserves_domain_validation(path: JsonPath, value: object, reason: str) -> None:
    document: dict[str, object] = dict(encode_chat(_chat()))
    set_json_path(document, path, value)
    with pytest.raises(JsonValidationError, match=reason):
        decode_chat(document)


@pytest.mark.parametrize("name", [" New  character ", {"given": " New ", "family": " character "}])
def test_legacy_draft_names_are_normalised_before_migration(name: object) -> None:
    character = decode_character({"id": "legacy123", "name": name})

    assert character.is_draft and character.name_parts is None
    assert decode_character(encode_character(character)) == character


@pytest.mark.parametrize("version", [None, True, "1", 1.0, 0, -1])
def test_invalid_explicit_versions_cannot_enter_legacy_migration(version: object) -> None:
    for decode in (decode_chat, decode_character):
        with pytest.raises(JsonValidationError, match="schema_version"):
            decode({"schema_version": version})


def test_future_versions_are_rejected_before_interpreting_other_fields() -> None:
    for decode, version in ((decode_chat, CHAT_SCHEMA_VERSION), (decode_character, CHARACTER_SCHEMA_VERSION)):
        with pytest.raises(FutureSchemaVersionError) as error:
            decode({"schema_version": version + 1, "unrecognised_future_field": ["future"]})
        assert error.value.version == version + 1
        assert error.value.supported_version == version


@pytest.mark.parametrize("version", [5, 6])
def test_older_chats_preserve_image_drafts_without_inventing_generation_metadata(version: int) -> None:
    chat = _chat()
    if version == 5:
        chat.image_draft = None
    document: dict[str, object] = dict(encode_chat(chat))
    document["schema_version"] = version
    if version == 5:
        del document["image_draft"]
    else:
        draft = cast(dict[str, object], document["image_draft"])
        del draft["parameters"], draft["source"], draft["locked_ratio"], draft["crop"]
    for message in cast(list[dict[str, object]], document["messages"]):
        del message["image_generation"]
    untouched = copy.deepcopy(document)
    assert decode_chat(document) == chat
    assert document == untouched


def test_v7_chat_keeps_image_settings_without_a_source() -> None:
    chat = _chat()
    chat.messages.append(
        Message(
            role="assistant",
            content="prompt",
            images=chat.draft_images,
            attributions=chat.messages[-1].attributions,
            image_generation=ImageGeneration((ImageSetting("seed", "Seed", 42),), 1.0),
        )
    )
    document = encode_chat(chat)
    document["schema_version"] = 7
    draft = document["image_draft"]
    generation = document["messages"][-1]["image_generation"]
    assert draft and generation
    del cast(dict[str, object], draft)["locked_ratio"]
    for value in (draft, generation):
        del cast(dict[str, object], value)["source"]
        del cast(dict[str, object], value)["crop"]
    untouched = copy.deepcopy(document)
    assert decode_chat(document) == chat
    assert document == untouched


def test_v8_chat_keeps_the_source_and_dimensions_without_inventing_a_ratio_lock() -> None:
    chat = _chat()
    assert chat.image_draft
    chat.image_draft = replace(
        chat.image_draft, source=chat.draft_images[0], parameters=(("1.width", "1360"), ("1.height", "768"))
    )
    document = encode_chat(chat)
    document["schema_version"] = 8
    draft = document["image_draft"]
    assert draft
    del cast(dict[str, object], draft)["locked_ratio"]
    del cast(dict[str, object], draft)["crop"]
    untouched = copy.deepcopy(document)
    assert decode_chat(document) == chat
    assert document == untouched
    chat.image_draft = replace(chat.image_draft, locked_ratio=AspectRatio(16, 9))
    assert decode_chat(encode_chat(chat)) == chat


def test_v9_chat_keeps_ratio_lock_and_original_sources_until_explicitly_cropped() -> None:
    chat = _chat()
    assert chat.image_draft
    source = chat.draft_images[0]
    chat.image_draft = replace(chat.image_draft, source=source, locked_ratio=AspectRatio(16, 9))
    chat.messages.append(
        Message(
            role="assistant",
            content="prompt",
            images=(source,),
            attributions=chat.messages[-1].attributions,
            image_generation=ImageGeneration((), 1.0, source),
        )
    )
    document = encode_chat(chat)
    document["schema_version"] = 9
    for value in (document["image_draft"], document["messages"][-1]["image_generation"]):
        del cast(dict[str, object], value)["crop"]
    untouched = copy.deepcopy(document)
    assert decode_chat(document) == chat
    assert document == untouched
    chat.image_draft = replace(chat.image_draft, crop=ImageCrop(2, 3, 32, 18))
    assert decode_chat(encode_chat(chat)) == chat


@pytest.mark.parametrize("version", [None, 1, 2, 3, 4])
def test_legacy_chats_migrate_then_round_trip_without_mutating_the_source(version: int | None) -> None:
    document: dict[str, object] = {
        "id": "legacy123",
        "title": "Historical title",
        "created_at": "123.5",
        "updated_at": None,
        "character": {"id": "mira", "name": "Mira", "revision": 1},
        "messages": [{"role": "user", "content": "Keep me", "created_at": "100"}],
        "postprocess_british_spellings": None,
    }
    if version is not None:
        document["schema_version"] = version
    if version is None or version < 4:
        document["model"] = "old-model"
        document["sampling_overrides"] = {"temperature": 0.5}
        set_json_path(document, ("messages", 0, "model"), "")
        set_json_path(document, ("messages", 0, "continuity_rewrite"), "")
    original = copy.deepcopy(document)

    migrated = decode_chat(document)

    assert document == original
    assert migrated.id == "legacy123"
    assert migrated.created_at == 123.5
    assert migrated.messages[0].created_at == migrated.messages[0].updated_at == 100.0
    assert migrated.messages[0].content == "Keep me"
    assert migrated.prompt_mode is ChatPromptMode.ROLEPLAY
    assert migrated.postprocess_british_spellings is True
    assert decode_chat(encode_chat(migrated)) == migrated


@pytest.mark.parametrize("name", ["Mira Ash", {"given": "Mira", "family": "Ash"}, {"given": "Mira"}])
def test_unversioned_characters_migrate_names_and_component_defaults(name: object) -> None:
    document: dict[str, object] = {
        "id": "legacy123",
        "name": name,
        "created_at": "123.5",
        "fields": [{"id": "role", "label": "Role"}],
        "presets": {"base": "builtin:humanoid"},
    }
    original = copy.deepcopy(document)
    migrated = decode_character(document)

    assert document == original
    assert migrated.name_parts is not None and migrated.name_parts.given_name == "Mira"
    assert migrated.created_at == 123.5
    assert migrated.fields[0].kind == "short_text" and migrated.fields[0].value == ""
    assert migrated.presets.extra_ids == ()
    assert decode_character(encode_character(migrated)) == migrated


@pytest.mark.parametrize("decode", [decode_chat, decode_character])
@pytest.mark.parametrize("raw", [None, [], "text", 12, {1: "non-string key"}])
def test_document_roots_are_strict(decode: Callable[[object], Chat | Character], raw: object) -> None:
    with pytest.raises(JsonValidationError):
        decode(raw)


@pytest.mark.parametrize("future", [False, True])
@pytest.mark.parametrize("invalid", [123, "\ud800"])
def test_isolated_documents_remain_intact_and_cannot_be_overwritten(
    tmp_path: Path, future: bool, invalid: object
) -> None:
    chats = ChatStorage(tmp_path / "chats.json")
    characters = CharacterStorage(tmp_path / "characters")
    chat = _chat()
    character = _character()
    chat_document: dict[str, object] = dict(encode_chat(chat))
    character_document: dict[str, object] = dict(encode_character(character))
    chat_document["system_prompt"] = invalid
    character_document["name"] = {"given": invalid, "family": ""}
    if future:
        chat_document["schema_version"] = CHAT_SCHEMA_VERSION + 1
        character_document["schema_version"] = CHARACTER_SCHEMA_VERSION + 1
    for path, document in (
        (chats.path_for(chat.id), chat_document),
        (characters.path_for(character.id), character_document),
    ):
        path.write_text(json.dumps(document), encoding="utf-8")
    originals = {path: path.read_bytes() for path in (chats.path_for(chat.id), characters.path_for(character.id))}

    assert chats.load_all() == [] and characters.load_all() == []
    assert chats.isolated_count == characters.isolated_count == 1
    chats.save_all([])
    with pytest.raises(ValueError, match="isolated chat"):
        chats.save_all([chat])
    with pytest.raises(ValueError, match="isolated character"):
        characters.save(character)
    assert all(path.read_bytes() == content for path, content in originals.items())


@pytest.mark.parametrize("version", [None, 1, 2, 3, 4])
def test_legacy_chat_normalises_required_text_without_changing_content(version: int | None) -> None:
    image: dict[str, object] = {
        "id": " " + "a" * 64 + " ",
        "name": " image.png ",
        "media_type": " image/png ",
        "width": 10,
        "height": 20,
        "size_bytes": 30,
    }
    document: dict[str, object] = {
        "character": {"id": " mira ", "name": " Mira Ash ", "revision": 1},
        "draft_images": [image],
        "messages": [{"role": "user", "content": "  Keep whitespace.\n", "images": [image]}],
    }
    if version is not None:
        document["schema_version"] = version
    original = copy.deepcopy(document)

    chat = decode_chat(document)

    assert document == original
    assert chat.character_cast == (CharacterChatBinding("mira", "Mira Ash", 1),)
    assert chat.draft_images == chat.messages[0].images
    assert chat.draft_images[0].id == "a" * 64
    assert chat.draft_images[0].name == "image.png"
    assert chat.messages[0].content == "  Keep whitespace.\n"
    assert decode_chat(encode_chat(chat)) == chat


def test_legacy_character_identity_and_fields_still_match_their_stored_file(tmp_path: Path) -> None:
    storage = CharacterStorage(tmp_path / "characters")
    document: dict[str, object] = {
        "id": " mira ",
        "name": "Mira",
        "fields": [{"id": " role ", "label": " Role ", "value": "  Pilot.\n"}],
    }
    original = copy.deepcopy(document)
    path = storage.path_for("mira")
    path.write_text(json.dumps(document), encoding="utf-8")

    assert decode_character(document).id == "mira"
    assert document == original
    [character] = storage.load_all()
    assert character.fields == [CharacterField(id="role", label="Role", value="  Pilot.\n")]
    assert storage.isolated_count == 0
    storage.save(character)
    assert storage.load_all() == [character]


@pytest.mark.parametrize("version", [None, 1, 2, 3, 4, CHAT_SCHEMA_VERSION])
def test_duplicate_message_ids_are_rejected_before_loading(version: int | None) -> None:
    document: dict[str, object] = dict(encode_chat(_chat()))
    set_json_path(document, ("messages", 1, "id"), "user123")
    if version is None:
        del document["schema_version"]
    else:
        document["schema_version"] = version

    with pytest.raises(JsonValidationError, match="chat.messages: duplicate message id"):
        decode_chat(document)


@pytest.mark.parametrize("character", [False, True])
@pytest.mark.parametrize("document_id", ["has space", "has.dot", "../outside", "padded ", ""])
def test_document_ids_must_fit_the_storage_namespace(character: bool, document_id: str) -> None:
    model = _character() if character else _chat()
    document: dict[str, object] = dict(model.to_dict())
    document["id"] = document_id
    decode = decode_character if character else decode_chat
    with pytest.raises(JsonValidationError, match="id"):
        decode(document)
    model.id = document_id
    with pytest.raises(ValueError, match="id"):
        model.to_dict()


def test_legacy_messages_receive_independent_defaults_and_distinct_missing_ids() -> None:
    migrated = migrate_chat({"messages": [{"content": "First"}, {"content": "Second"}]})
    chat = decode_chat(migrated)
    assert len({message.id for message in chat.messages}) == 2
    messages = cast(list[MessageJSON], migrated["messages"])
    assert messages[0]["images"] is not messages[1]["images"]
    assert messages[0]["attributions"] is not messages[1]["attributions"]


def test_legacy_migration_does_not_generate_new_ids_for_identified_messages() -> None:
    generated_ids: list[int] = []
    for count in (16, 160):
        messages = [{"id": f"message{index}"} for index in range(count)]
        with patch("jouzetsu.models.uuid.uuid4", wraps=uuid.uuid4) as generate_id:
            chat = decode_chat({"messages": messages})
        generated_ids.append(generate_id.call_count)
        assert [message.id for message in chat.messages] == [message["id"] for message in messages]
    assert generated_ids[0] == generated_ids[1]


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        pytest.param(chr(0xD800), id="high-surrogate"),
        pytest.param(chr(0xDFFF), id="low-surrogate"),
        pytest.param(chr(0xD800) + chr(0xDFFF), id="surrogate-pair"),
    ],
)
def test_invalid_chat_records_fail_before_any_file_changes(tmp_path: Path, value: float | str) -> None:
    storage = ChatStorage(tmp_path / "chats.json")
    retained = Chat(title="Retained")
    deleted = Chat(title="Keep until the batch is valid")
    other = Chat(title="Original")
    storage.save_all([retained, deleted, other])
    originals = {
        storage.path_for(chat.id): storage.path_for(chat.id).read_bytes() for chat in (retained, deleted, other)
    }
    other.set_manual_title("Changed")
    record = retained.to_dict()
    if isinstance(value, str):
        record["title"] = value
    else:
        record["created_at"] = value

    with pytest.raises(ValueError, match="JSON compliant|surrogates not allowed"):
        storage.save_records((other.to_dict(), record), deleted_chat_ids=(deleted.id,))

    assert all(path.read_bytes() == content for path, content in originals.items())
    assert not list(storage.trash_directory.iterdir())


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_character_records_cannot_replace_valid_documents(tmp_path: Path, value: float) -> None:
    storage = CharacterStorage(tmp_path / "characters")
    character = _character()
    storage.save(character)
    path = storage.path_for(character.id)
    original = path.read_bytes()
    character.updated_at = value

    with pytest.raises(ValueError, match="JSON compliant"):
        storage.save(character)

    assert path.read_bytes() == original


def test_invalid_deletion_ids_fail_before_deleting_or_writing_chats(tmp_path: Path) -> None:
    storage = ChatStorage(tmp_path / "chats.json")
    retained = Chat(title="Retained")
    deleted = Chat(title="Keep until all deletion IDs are valid")
    storage.save_all((retained, deleted))
    originals = {storage.path_for(chat.id): storage.path_for(chat.id).read_bytes() for chat in (retained, deleted)}
    retained.set_manual_title("Changed")

    with (
        patch.object(storage, "delete", wraps=storage.delete) as delete,
        pytest.raises(ValueError, match="alphanumeric"),
    ):
        storage.save_records((retained.to_dict(),), deleted_chat_ids=(deleted.id, "../invalid"))

    delete.assert_not_called()
    assert all(path.read_bytes() == content for path, content in originals.items())
    assert not list(storage.trash_directory.iterdir())
