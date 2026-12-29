"""Intentional conversions for historical chat and character documents.

Chat v2 added images, v3 added inference profiles and receipts, v4 retired the
single-backend fields, v5 added generated titles, v6 added image drafts and
v7 added workflow controls and image generation metadata. v8 added source images.
v9 added the image draft's aspect ratio lock. v10 added non-destructive source cropping.
Only historical documents receive defaults here.
"""

from __future__ import annotations

import time

from .json_codec import JsonDecoder
from .models import (
    CHARACTER_SCHEMA_VERSION,
    CHAT_SCHEMA_VERSION,
    Character,
    CharacterName,
    Chat,
    ChatPromptMode,
    ChatTitleSource,
    Message,
    MessageJSON,
    new_document_id,
)

type JsonObject = dict[str, object]


def migrate_chat(raw: object) -> JsonObject:
    decoder = JsonDecoder()
    values = decoder.mapping(raw, path="chat")
    version = decoder.document_version(values, path="chat", supported=CHAT_SCHEMA_VERSION)
    if version == CHAT_SCHEMA_VERSION:
        return values
    if version in (5, 6, 7, 8, 9):
        values["schema_version"] = CHAT_SCHEMA_VERSION
        if version == 5:
            values["image_draft"] = None
        elif values.get("image_draft") is not None:
            draft = decoder.mapping(values["image_draft"], path="chat.image_draft")
            if version == 6:
                draft["parameters"] = {}
            if version < 8:
                draft["source"] = None
            if version < 9:
                draft["locked_ratio"] = None
            draft["crop"] = None
            values["image_draft"] = draft
        messages: list[JsonObject] = []
        for index, raw_message in enumerate(decoder.list(values.get("messages"), path="chat.messages")):
            path = f"chat.messages[{index}]"
            message = decoder.mapping(raw_message, path=path)
            if version < 7:
                message["image_generation"] = None
            elif message.get("image_generation") is not None:
                generation = decoder.mapping(message["image_generation"], path=f"{path}.image_generation")
                if version < 8:
                    generation["source"] = None
                generation["crop"] = None
                message["image_generation"] = generation
            messages.append(message)
        values["messages"] = messages
        decoder.raise_if_invalid()
        return values

    now = time.time()
    defaults = Chat(created_at=now, updated_at=now).to_dict()
    migrated: JsonObject = {**defaults, **values, "schema_version": CHAT_SCHEMA_VERSION}
    _legacy_timestamps(decoder, migrated, path="chat", created_default=now, updated_default=now)
    for name in ("postprocess_british_spellings", "save_reasoning"):
        if migrated[name] is None:
            migrated[name] = defaults[name]
    if not migrated["id"]:
        migrated["id"] = defaults["id"]
    if "title_source" not in values:
        migrated["title_source"] = (
            ChatTitleSource.AUTO.value if migrated["title"] == "New chat" else ChatTitleSource.MANUAL.value
        )
    if "character" in values:
        if "character_cast" in values:
            decoder.issue("chat.character", "cannot define both character and character_cast")
        character = migrated.pop("character")
        migrated["character_cast"] = [] if character is None else [character]
    if migrated["prompt_mode"] is None and migrated["character_cast"]:
        migrated["prompt_mode"] = ChatPromptMode.ROLEPLAY.value
    migrated["character_cast"] = _legacy_objects(
        decoder, migrated["character_cast"], path="chat.character_cast", trimmed_fields=("id", "name")
    )
    migrated["draft_images"] = _legacy_objects(
        decoder, migrated["draft_images"], path="chat.draft_images", trimmed_fields=("id", "name", "media_type")
    )

    retired_fields = version is None or version < 4
    if retired_fields:
        for name in ("model", "sampling_overrides"):
            migrated.pop(name, None)
    raw_messages = decoder.list(migrated["messages"], path="chat.messages")
    migrated["messages"] = []
    if raw_messages:
        message_defaults = Message(created_at=now, updated_at=now).to_dict()
        migrated["messages"] = [
            _migrate_message(
                decoder,
                message,
                path=f"chat.messages[{index}]",
                defaults=message_defaults,
                retired_fields=retired_fields,
            )
            for index, message in enumerate(raw_messages)
        ]
    return decoder.construct(lambda: migrated, path="chat")


def _migrate_message(
    decoder: JsonDecoder, raw: object, *, path: str, defaults: MessageJSON, retired_fields: bool
) -> JsonObject:
    values = decoder.mapping(raw, path=path)
    migrated: JsonObject = {**defaults, **values}
    if not values.get("id"):
        migrated["id"] = new_document_id()
    if "attributions" not in values:
        migrated["attributions"] = defaults["attributions"].copy()
    if "updated_at" not in values:
        migrated["updated_at"] = None
    _legacy_timestamps(decoder, migrated, path=path, created_default=defaults["created_at"])
    migrated["images"] = _legacy_objects(
        decoder, migrated["images"], path=f"{path}.images", trimmed_fields=("id", "name", "media_type")
    )
    if retired_fields:
        for name in ("model", "continuity_rewrite"):
            migrated.pop(name, None)
    return migrated


def migrate_character(raw: object) -> JsonObject:
    decoder = JsonDecoder()
    values = decoder.mapping(raw, path="character")
    version = decoder.document_version(values, path="character", supported=CHARACTER_SCHEMA_VERSION)
    if version == CHARACTER_SCHEMA_VERSION:
        return values

    now = time.time()
    defaults = Character(is_draft=True, created_at=now, updated_at=now).to_dict()
    migrated: JsonObject = {
        **{key: value for key, value in defaults.items() if key != "id"},
        **values,
        "schema_version": CHARACTER_SCHEMA_VERSION,
    }
    _trim_legacy_text(migrated, ("id",))
    # The original format required an identity and name, including onboarding's
    # literal "New character" sentinel. Do not generate an identity for it.
    name = values.get("name")
    if isinstance(name, str):
        display_name = name
        parts = decoder.construct(lambda: CharacterName.from_display_name(display_name), path="character.name")
        name = parts.to_dict()
    elif name is not None:
        name_values = decoder.mapping(name, path="character.name")
        name_values.setdefault("family", "")
        name = CharacterName.from_dict(name_values).to_dict()
    else:
        decoder.issue("character.name", "legacy name must be text or a structured name")
    is_draft = name == {"given": "New", "family": "character"}
    migrated["name"] = None if is_draft else name
    migrated["is_draft"] = is_draft
    _legacy_timestamps(decoder, migrated, path="character", created_default=now, updated_default=now)
    fields = _legacy_objects(decoder, migrated["fields"], path="character.fields", trimmed_fields=("id", "label"))
    for profile_field in fields:
        profile_field.setdefault("kind", "short_text")
        profile_field.setdefault("value", "")
    migrated["fields"] = fields
    if "presets" in values:
        migrated["presets"] = {"base": "", "extras": [], **decoder.mapping(values["presets"], path="character.presets")}
    return decoder.construct(lambda: migrated, path="character")


def _legacy_objects(
    decoder: JsonDecoder, raw: object, *, path: str, trimmed_fields: tuple[str, ...]
) -> list[JsonObject]:
    values: list[JsonObject] = []
    for index, item in enumerate(decoder.list(raw, path=path)):
        item_values = decoder.mapping(item, path=f"{path}[{index}]")
        _trim_legacy_text(item_values, trimmed_fields)
        values.append(item_values)
    return values


def _trim_legacy_text(values: JsonObject, fields: tuple[str, ...]) -> None:
    """Retain historical whitespace normalization without coercing invalid types."""

    for name in fields:
        value = values.get(name)
        if isinstance(value, str):
            values[name] = value.strip()


def _legacy_timestamps(
    decoder: JsonDecoder,
    values: JsonObject,
    *,
    path: str,
    created_default: float,
    updated_default: float | None = None,
) -> None:
    """Retain numeric timestamp strings and historical null/missing defaults."""

    created_at = _legacy_timestamp(
        decoder, values.get("created_at"), path=f"{path}.created_at", default=created_default
    )
    values["created_at"] = created_at
    values["updated_at"] = _legacy_timestamp(
        decoder,
        values.get("updated_at"),
        path=f"{path}.updated_at",
        default=created_at if updated_default is None else updated_default,
    )


def _legacy_timestamp(decoder: JsonDecoder, raw: object, *, path: str, default: float) -> float:
    if raw is None:
        return default
    if isinstance(raw, str):
        try:
            raw = float(raw)
        except ValueError, OverflowError:
            decoder.issue(path, "must be a non-negative finite number")
            return default
    value = decoder.timestamp(raw, path=path)
    return value
