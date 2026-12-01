from __future__ import annotations

import math
from dataclasses import replace
from typing import cast
from unittest.mock import patch

import pytest

from jouzetsu.character_presets import BASE_CHARACTER_PRESETS, EXTRA_CHARACTER_PRESETS
from jouzetsu.json_codec import JsonValidationError
from jouzetsu.models import (
    CHAT_SCHEMA_VERSION,
    CHAT_TITLE_MAX_LENGTH,
    Character,
    CharacterChatBinding,
    CharacterField,
    CharacterName,
    CharacterPresetSelection,
    Chat,
    ChatPromptMode,
    ChatTitleSource,
    Message,
    character_cast_chat_title,
    chat_prompt_mode_from_text,
    compiled_character_cast_system_prompt,
    compiled_character_chat_system_prompt,
)


@pytest.mark.parametrize("timestamp", ["NaN", "Infinity", "-Infinity", -1])
def test_message_rejects_non_finite_or_negative_timestamp(timestamp: object) -> None:
    document: dict[str, object] = dict(Message().to_dict())
    document["created_at"] = timestamp
    with pytest.raises(JsonValidationError, match="message.created_at"):
        _ = Message.from_dict(document)


@pytest.mark.parametrize("timestamp", ["NaN", "Infinity", "-Infinity", -1])
def test_chat_rejects_non_finite_or_negative_timestamp(timestamp: object) -> None:
    with pytest.raises(JsonValidationError, match="chat.created_at"):
        _ = Chat.from_dict({"created_at": timestamp})


def test_legacy_message_accepts_finite_non_negative_timestamp() -> None:
    message = Chat.from_dict({"messages": [{"role": "user", "created_at": "123.5"}]}).messages[0]

    assert math.isfinite(message.created_at)
    assert message.created_at == 123.5
    assert message.updated_at == 123.5


@pytest.mark.parametrize("existing_duplicates", [False, True])
def test_chat_apply_rejects_ambiguous_transcripts_before_publishing(existing_duplicates: bool) -> None:
    chat = Chat(
        title="Original", messages=[Message(id="first", content="First"), Message(id="second", content="Second")]
    )
    candidate = chat.copy()
    candidate.title = "Changed"
    candidate.messages[0].content = "Revised"
    malformed = chat if existing_duplicates else candidate
    malformed.messages[1].id = "first"
    messages = list(chat.messages)

    with pytest.raises(ValueError, match="duplicate message id"):
        chat.apply(candidate)

    assert chat.title == "Original"
    assert chat.messages == messages
    assert [message.content for message in chat.messages] == ["First", "Second"]


def test_chat_encoding_rejects_duplicate_message_ids() -> None:
    chat = Chat(messages=[Message(id="same"), Message(id="same")])
    with pytest.raises(ValueError, match="duplicate message id"):
        chat.to_dict()


def test_applying_a_draft_preserves_the_shared_transcript() -> None:
    chat = Chat(messages=[Message(content="First"), Message(content="Second")])
    candidate = replace(chat, draft="Next message")
    with patch.object(Chat, "message_index", side_effect=AssertionError("draft traversed messages")):
        chat.apply(candidate)
    assert chat.draft == "Next message"
    assert chat.messages is candidate.messages


def test_message_updated_at_round_trips_separately_from_created_at() -> None:
    message = Message(role="assistant", content="Revised", created_at=123.5, updated_at=456.0)

    reloaded = Message.from_dict(message.to_dict())

    assert reloaded.created_at == 123.5
    assert reloaded.updated_at == 456.0


def test_message_content_update_preserves_created_at() -> None:
    message = Message(role="user", content="Original", created_at=123.5, updated_at=123.5)

    with patch("jouzetsu.models.time.time", return_value=456.0):
        message.update_content("Revised")

    assert message.content == "Revised"
    assert message.created_at == 123.5
    assert message.updated_at == 456.0


def test_chat_postprocess_british_spellings_round_trips() -> None:
    chat = Chat(postprocess_british_spellings=True)

    reloaded = Chat.from_dict(chat.to_dict())

    assert reloaded.postprocess_british_spellings is True


def test_chat_document_schema_version_round_trips_and_loads_legacy_documents() -> None:
    chat = Chat(title="Versioned chat")
    document = chat.to_dict()
    legacy_document: dict[str, object] = dict(document)
    _ = legacy_document.pop("schema_version")

    assert document["schema_version"] == CHAT_SCHEMA_VERSION
    assert Chat.from_dict(document) == chat
    assert Chat.from_dict(legacy_document).to_dict()["schema_version"] == CHAT_SCHEMA_VERSION


def test_chat_rejects_a_future_document_schema_version() -> None:
    document: dict[str, object] = dict(Chat().to_dict())
    document["schema_version"] = CHAT_SCHEMA_VERSION + 1

    with pytest.raises(ValueError, match=f"newer than supported version {CHAT_SCHEMA_VERSION}"):
        _ = Chat.from_dict(document)


def test_chat_enables_british_spelling_postprocessing_by_default() -> None:
    chat = Chat.from_dict({})

    assert Chat().postprocess_british_spellings is True
    assert chat.postprocess_british_spellings is True


def test_message_reasoning_round_trips_and_is_cleared_by_a_content_edit() -> None:
    message = Message(
        role="assistant",
        content="Answer",
        reasoning="Reviewed the request before responding.",
    )

    reloaded = Message.from_dict(message.to_dict())
    reloaded.update_content("Edited answer")

    assert message.reasoning == "Reviewed the request before responding."
    assert reloaded.reasoning == ""


def test_message_rejects_invalid_reasoning() -> None:
    document: dict[str, object] = dict(Message(role="assistant").to_dict())
    document["reasoning"] = ["not text"]
    with pytest.raises(JsonValidationError, match="message.reasoning: must be a string"):
        _ = Message.from_dict(document)

    with pytest.raises(ValueError, match="only assistant messages can have reasoning"):
        _ = Message(role="user", content="Question", reasoning="Not allowed")


def test_chat_enables_reasoning_persistence_by_default() -> None:
    assert Chat().save_reasoning is True
    assert Chat.from_dict({}).save_reasoning is True


def test_chat_title_source_round_trips() -> None:
    chat = Chat()
    chat.set_manual_title("New chat")

    reloaded = Chat.from_dict(chat.to_dict())

    assert reloaded.title == "New chat"
    assert reloaded.title_source is ChatTitleSource.MANUAL


def test_chat_rejects_invalid_explicit_title_source_value() -> None:
    with pytest.raises(ValueError, match="title_source"):
        _ = Chat.from_dict({"title_source": "invalid"})


def test_chat_constructor_rejects_an_untyped_title_source() -> None:
    with pytest.raises(TypeError, match="ChatTitleSource"):
        _ = Chat(title_source=cast(ChatTitleSource, cast(object, "auto")))


@pytest.mark.parametrize("content", ['"Concise Chat Title"', "  Concise\nChat\tTitle  ", "\"'Concise Chat Title'\""])
def test_generated_title_is_normalised_and_round_trips(content: str) -> None:
    chat = Chat()
    chat.set_generated_title(content)
    assert chat.title == "Concise Chat Title"
    assert Chat.from_dict(chat.to_dict()).title_source is ChatTitleSource.GENERATED


@pytest.mark.parametrize("title", ["'Twas the Night", "’Tis the Season", "The Artists’"])
def test_generated_title_preserves_unpaired_apostrophes(title: str) -> None:
    chat = Chat()
    chat.set_generated_title(f'"{title}"')
    assert chat.title == title


def test_generated_titles_retain_the_existing_truncation_limit() -> None:
    chat = Chat()
    chat.set_generated_title("A" * (CHAT_TITLE_MAX_LENGTH + 20))
    assert chat.title == "A" * (CHAT_TITLE_MAX_LENGTH - 1) + "…"


@pytest.mark.parametrize("content", ["", " \n ", '""', "“ ”"])
def test_empty_generated_title_is_rejected(content: str) -> None:
    with pytest.raises(ValueError, match="empty"):
        Chat().set_generated_title(content)


@pytest.mark.parametrize("title_source", [1, None])
def test_chat_rejects_non_text_explicit_title_source(title_source: object) -> None:
    with pytest.raises(JsonValidationError, match="title_source"):
        _ = Chat.from_dict({"title_source": title_source})


def test_chat_fork_preserves_chat_settings_and_message_reasoning() -> None:
    chat = Chat(postprocess_british_spellings=True, save_reasoning=False)
    _ = chat.add_message("user", "Hello")
    message = chat.add_message("assistant", "Answer")
    message.set_reasoning("Source trace")

    forked = chat.fork_through(message.id)

    assert forked.postprocess_british_spellings is True
    assert forked.save_reasoning is False
    assert forked.messages[-1].reasoning == "Source trace"


def test_character_uses_its_own_field_schema_and_compiles_only_populated_values() -> None:
    character = Character(
        name_parts=CharacterName("Mira"),
        fields=[
            CharacterField(label="Personality", kind="long_text", value="Warm and observant."),
            CharacterField(label="Height", value=""),
        ],
    )

    prompt = character.compiled_system_prompt()
    reloaded = Character.from_dict(character.to_dict())

    assert "You are roleplaying as Mira." in prompt
    assert "Personality: Warm and observant." in prompt
    assert "Height:" not in prompt
    assert reloaded == character


def test_character_name_supports_an_optional_family_name() -> None:
    full_name = CharacterName.from_display_name("Mira Ash")
    mononym = CharacterName(given_name=" Mira ", family_name=" ")
    character = Character(name_parts=mononym)

    assert full_name.given_name == "Mira"
    assert full_name.family_name == "Ash"
    assert full_name.display_name == "Mira Ash"
    assert mononym.display_name == "Mira"
    assert character.name_parts == CharacterName(given_name="Mira")
    assert character.compiled_system_prompt().startswith("You are roleplaying as Mira.\n\n")


def test_character_name_round_trips_multiword_parts_and_loads_legacy_display_names() -> None:
    name = CharacterName(given_name="Mary Jane", family_name="van Helsing")
    character = Character(name_parts=name)
    serialized = character.to_dict()
    reloaded = Character.from_dict(serialized)
    legacy = Character.from_dict({"id": "legacy123", "name": "Mira Ash"})

    assert serialized["schema_version"] == 1
    assert serialized["name"] == {"given": "Mary Jane", "family": "van Helsing"}
    assert serialized["is_draft"] is False
    assert reloaded.name_parts == name
    assert reloaded.name == "Mary Jane van Helsing"
    assert legacy.name_parts == CharacterName(given_name="Mira", family_name="Ash")
    assert legacy.is_draft is False


def test_character_draft_state_preserves_onboarding_and_allows_the_literal_old_name() -> None:
    draft = Character.draft()
    draft_document = draft.to_dict()
    named = draft.revised_profile(CharacterName("New", "character"), [])

    assert draft.is_draft is True
    assert draft.name_parts is None
    assert draft_document["schema_version"] == 1
    assert draft_document["is_draft"] is True
    assert draft_document["name"] is None
    assert Character.from_dict(draft_document) == draft
    assert named.is_draft is False
    assert named.name == "New character"
    assert named.compiled_system_prompt().startswith("You are roleplaying as New character.\n\n")


def test_legacy_default_character_name_migrates_to_an_explicit_draft() -> None:
    legacy_document: dict[str, object] = {
        "id": "legacy123",
        "name": "New character",
        "fields": [
            {
                "id": "role",
                "label": "Role",
                "kind": "short_text",
                "value": "Pilot",
            }
        ],
        "presets": {"base": "builtin:humanoid", "extras": ["builtin:voice"]},
    }

    migrated = Character.from_dict(legacy_document)
    canonical_document = migrated.to_dict()

    assert migrated.is_draft is True
    assert migrated.name_parts is None
    assert migrated.fields[0].value == "Pilot"
    assert migrated.presets == CharacterPresetSelection(base_id="builtin:humanoid", extra_ids=("builtin:voice",))
    assert canonical_document["schema_version"] == 1
    assert canonical_document["is_draft"] is True
    assert canonical_document["name"] is None
    assert Character.from_dict(canonical_document) == migrated


def test_character_rejects_a_future_document_schema_version() -> None:
    document: dict[str, object] = dict(Character(name_parts=CharacterName("Mira")).to_dict())
    document["schema_version"] = 2

    with pytest.raises(ValueError, match="newer than supported version 1"):
        _ = Character.from_dict(document)


def test_character_preserves_selected_profile_templates_and_loads_older_profiles() -> None:
    character = Character(
        name_parts=CharacterName("Mira"),
        presets=CharacterPresetSelection(
            base_id="builtin:humanoid",
            extra_ids=("builtin:identity", "builtin:voice"),
        ),
    )
    serialized = character.to_dict()
    reloaded = Character.from_dict(serialized)
    legacy = dict(serialized)
    _ = legacy.pop("presets")

    assert reloaded.presets == character.presets
    assert Character.from_dict(legacy).presets == CharacterPresetSelection()


def test_character_preset_selection_rejects_mutable_or_non_text_values() -> None:
    with pytest.raises(TypeError, match="base preset id must be text"):
        _ = CharacterPresetSelection(base_id=cast(str, 1))
    with pytest.raises(TypeError, match="immutable tuple"):
        _ = CharacterPresetSelection(extra_ids=cast(tuple[str, ...], ["builtin:identity"]))
    with pytest.raises(TypeError, match="preset ids must be text"):
        _ = CharacterPresetSelection(extra_ids=cast(tuple[str, ...], (1,)))


def test_character_preset_selection_rejects_invalid_persisted_value_types() -> None:
    with pytest.raises(JsonValidationError, match="presets.base: must be a string"):
        _ = CharacterPresetSelection.from_dict({"base": 1, "extras": []})
    with pytest.raises(JsonValidationError, match="presets.extras: must be a list"):
        _ = CharacterPresetSelection.from_dict({"base": "", "extras": "builtin:identity"})
    with pytest.raises(JsonValidationError, match=r"presets.extras\[1\]: must be a string"):
        _ = CharacterPresetSelection.from_dict({"base": "", "extras": ["builtin:identity", 1]})


def test_character_field_presets_have_one_base_layer_and_composable_extra_layer() -> None:
    assert {preset.layer for preset in BASE_CHARACTER_PRESETS} == {"base"}
    assert {preset.layer for preset in EXTRA_CHARACTER_PRESETS} == {"extra"}
    assert all(preset.fields for preset in (*BASE_CHARACTER_PRESETS, *EXTRA_CHARACTER_PRESETS))
    assert all(preset.fields_json().startswith("[") for preset in (*BASE_CHARACTER_PRESETS, *EXTRA_CHARACTER_PRESETS))


def test_character_revised_profile_only_advances_revision_when_data_changes() -> None:
    field = CharacterField(label="Role", value="Pilot")
    character = Character(name_parts=CharacterName("Mira"), revision=3, fields=[field])

    unchanged = character.revised_profile(CharacterName("Mira"), [field])

    assert unchanged is character
    assert character.revision == 3

    revised = character.revised_profile(
        CharacterName("Mira"),
        [CharacterField(id=field.id, label="Role", value="Navigator")],
    )

    assert revised is not character
    assert character.revision == 3
    assert revised.revision == 4
    assert revised.fields[0].value == "Navigator"


def test_character_revised_profile_advances_revision_when_template_choices_change() -> None:
    character = Character(name_parts=CharacterName("Mira"), revision=3)

    revised = character.revised_profile(
        CharacterName("Mira"),
        [],
        presets=CharacterPresetSelection(extra_ids=("builtin:identity",)),
    )

    assert revised.revision == 4
    assert revised.presets.extra_ids == ("builtin:identity",)


def test_character_chat_binding_round_trips_with_chat_and_fork() -> None:
    binding = CharacterChatBinding(id="abc123", name="Mira", revision=2)
    chat = Chat(character_cast=(binding,))
    message = chat.add_message("user", "Hello")

    reloaded = Chat.from_dict(chat.to_dict())
    forked = chat.fork_through(message.id)

    assert reloaded.character == binding
    assert forked.character == binding
    assert reloaded.character_cast == (binding,)
    assert forked.character_cast == (binding,)
    assert reloaded.prompt_mode is ChatPromptMode.ROLEPLAY
    assert forked.prompt_mode is ChatPromptMode.ROLEPLAY


def test_chat_migrates_a_legacy_single_character_binding_to_a_cast() -> None:
    binding = CharacterChatBinding(id="abc123", name="Mira", revision=2)
    chat = Chat(character_cast=(binding,))
    legacy_document: dict[str, object] = dict(chat.to_dict())
    _ = legacy_document.pop("schema_version")
    _ = legacy_document.pop("character_cast")
    _ = legacy_document.pop("prompt_mode")
    legacy_document["character"] = binding.to_dict()

    reloaded = Chat.from_dict(legacy_document)

    assert reloaded.character_cast == (binding,)
    assert reloaded.character == binding
    assert reloaded.prompt_mode is ChatPromptMode.ROLEPLAY
    assert "character" not in reloaded.to_dict()


def test_character_chat_prompt_mode_round_trips_with_its_prompt_snapshot() -> None:
    binding = CharacterChatBinding(id="abc123", name="Mira", revision=2)
    chat = Chat(
        character_cast=(binding,),
        prompt_mode=ChatPromptMode.CUSTOM,
        system_prompt="Answer in nautical metaphors.\n\nCharacter profile:\nRole: Pilot",
    )

    reloaded = Chat.from_dict(chat.to_dict())

    assert reloaded.prompt_mode is ChatPromptMode.CUSTOM
    assert reloaded.system_prompt == chat.system_prompt


def test_character_cast_compiles_one_collective_prompt_and_concise_title() -> None:
    mira = Character(
        id="mira123",
        name_parts=CharacterName("Mira"),
        fields=[CharacterField(label="Role", value="Cartographer")],
    )
    ren = Character(
        id="ren123",
        name_parts=CharacterName("Ren"),
        fields=[CharacterField(label="Role", value="Pilot")],
    )

    prompt = compiled_character_cast_system_prompt((mira, ren))

    assert "You are roleplaying as the following characters." in prompt
    assert "Mira:\nCharacter profile:\nRole: Cartographer" in prompt
    assert "Ren:\nCharacter profile:\nRole: Pilot" in prompt
    assert "Clearly attribute each speaker" in prompt
    assert character_cast_chat_title((mira, ren)) == "Mira & Ren"
    assert compiled_character_cast_system_prompt((mira,)) == mira.compiled_system_prompt()


def test_character_cast_rejects_duplicate_profiles() -> None:
    mira = Character(id="mira123", name_parts=CharacterName("Mira"))

    with pytest.raises(ValueError, match="duplicate characters"):
        _ = compiled_character_cast_system_prompt((mira, mira))
    with pytest.raises(ValueError, match="duplicate characters"):
        _ = Chat(character_cast=(mira.chat_binding(), mira.chat_binding()))


def test_character_prompt_modes_compile_assistant_story_and_custom_casts() -> None:
    mira = Character(
        id="mira123",
        name_parts=CharacterName("Mira"),
        fields=[CharacterField(label="Role", value="Cartographer")],
    )
    ren = Character(
        id="ren123",
        name_parts=CharacterName("Ren"),
        fields=[CharacterField(label="Role", value="Pilot")],
    )

    assistant_prompt = compiled_character_chat_system_prompt((mira, ren), mode=ChatPromptMode.ASSISTANT)
    story_prompt = compiled_character_chat_system_prompt(
        (mira, ren),
        mode=ChatPromptMode.STORY,
        story_direction="A cozy mystery aboard an airship.",
    )
    single_story_prompt = compiled_character_chat_system_prompt((mira,), mode=ChatPromptMode.STORY)
    custom_prompt = compiled_character_chat_system_prompt(
        (mira, ren),
        mode=ChatPromptMode.CUSTOM,
        custom_instruction="Answer in concise mission briefings.",
    )

    assert "collaborative assistant team" in assistant_prompt
    assert "Do not roleplay a scene unless the user asks." in assistant_prompt
    assert "Mira:\nCharacter profile:\nRole: Cartographer" in assistant_prompt
    assert story_prompt.startswith(
        "You are the narrator of an immersive collaborative story featuring the following characters."
    )
    assert "Story direction:\nA cozy mystery aboard an airship." in story_prompt
    assert "Ren:\nCharacter profile:\nRole: Pilot" in story_prompt
    assert "Write in third person" in story_prompt
    assert "featuring Mira." in single_story_prompt
    assert "Story direction:" not in single_story_prompt
    assert custom_prompt.startswith("Answer in concise mission briefings.")
    assert "Ren:\nCharacter profile:\nRole: Pilot" in custom_prompt
    assert "You are roleplaying" not in custom_prompt


def test_custom_prompt_mode_requires_an_instruction_and_modes_are_parsed_explicitly() -> None:
    mira = Character(id="mira123", name_parts=CharacterName("Mira"))

    with pytest.raises(ValueError, match="custom instruction cannot be empty"):
        _ = compiled_character_chat_system_prompt((mira,), mode=ChatPromptMode.CUSTOM)
    with pytest.raises(ValueError, match="unknown chat prompt mode"):
        _ = chat_prompt_mode_from_text("narrator")

    assert chat_prompt_mode_from_text(" assistant ") is ChatPromptMode.ASSISTANT
    assert chat_prompt_mode_from_text(" story ") is ChatPromptMode.STORY
