"""Strict codecs for character documents and their structured components."""

from __future__ import annotations

from .character_presets import CHARACTER_FIELD_KINDS, CharacterFieldKind
from .document_migrations import migrate_character
from .json_codec import JsonDecoder, validate_document_id
from .models import (
    CHARACTER_SCHEMA_VERSION,
    Character,
    CharacterField,
    CharacterFieldJSON,
    CharacterJSON,
    CharacterName,
    CharacterNameJSON,
    CharacterPresetSelection,
    CharacterPresetSelectionJSON,
)


def decode_character(raw: object) -> Character:
    decoder = JsonDecoder()
    path = "character"
    # For compatibility, v1 permits an omitted preset selection. A supplied
    # selection must satisfy the complete current shape.
    values = decoder.object(
        migrate_character(raw),
        path=path,
        required=CharacterJSON.__required_keys__ - {"presets"},
        optional=frozenset({"presets"}),
    )
    decoder.raise_if_invalid()
    character_id = decoder.string(values.get("id"), path=f"{path}.id", default="")
    decoder.construct(lambda: validate_document_id(character_id, document_name="character"), path=f"{path}.id")
    is_draft = decoder.boolean(values.get("is_draft"), path=f"{path}.is_draft", default=False)
    revision = decoder.integer(values.get("revision"), path=f"{path}.revision", default=1)
    created_at = decoder.timestamp(values.get("created_at"), path=f"{path}.created_at")
    updated_at = decoder.timestamp(values.get("updated_at"), path=f"{path}.updated_at")
    decoder.raise_if_invalid()
    name = decode_character_name(values["name"]) if values.get("name") is not None else None
    fields = [
        decode_character_field(item, path=f"{path}.fields[{index}]")
        for index, item in enumerate(decoder.list(values.get("fields"), path=f"{path}.fields"))
    ]
    presets = decode_character_presets(values["presets"]) if "presets" in values else CharacterPresetSelection()
    return decoder.construct(
        lambda: Character(
            id=character_id,
            name_parts=name,
            is_draft=is_draft,
            revision=revision,
            created_at=created_at,
            updated_at=updated_at,
            fields=fields,
            presets=presets,
        ),
        path=path,
    )


def decode_character_name(raw: object) -> CharacterName:
    decoder = JsonDecoder()
    path = "character.name"
    values = decoder.object(raw, path=path, required=CharacterNameJSON.__required_keys__)
    decoder.raise_if_invalid()
    given = decoder.string(values.get("given"), path=f"{path}.given", default="")
    family = decoder.string(values.get("family"), path=f"{path}.family", default="")
    return decoder.construct(lambda: CharacterName(given, family), path=path)


def decode_character_field(raw: object, *, path: str = "character.fields") -> CharacterField:
    decoder = JsonDecoder()
    values = decoder.object(raw, path=path, required=CharacterFieldJSON.__required_keys__)
    decoder.raise_if_invalid()
    field_id = decoder.string(values.get("id"), path=f"{path}.id", default="")
    label = decoder.string(values.get("label"), path=f"{path}.label", default="")
    kind: CharacterFieldKind = decoder.choice(values.get("kind"), path=f"{path}.kind", choices=CHARACTER_FIELD_KINDS)
    value = decoder.string(values.get("value"), path=f"{path}.value", default="")
    return decoder.construct(lambda: CharacterField(field_id, label, kind, value), path=path)


def decode_character_presets(raw: object) -> CharacterPresetSelection:
    decoder = JsonDecoder()
    path = "character.presets"
    values = decoder.object(raw, path=path, required=CharacterPresetSelectionJSON.__required_keys__)
    decoder.raise_if_invalid()
    base = decoder.string(values.get("base"), path=f"{path}.base", default="")
    extras = tuple(
        decoder.string(item, path=f"{path}.extras[{index}]", default="")
        for index, item in enumerate(decoder.list(values.get("extras"), path=f"{path}.extras"))
    )
    return decoder.construct(lambda: CharacterPresetSelection(base, extras), path=path)


def encode_character_name(character_name: CharacterName) -> CharacterNameJSON:
    """Return the structured persistence shape for this name."""

    return {"given": character_name.given_name, "family": character_name.family_name}


def encode_character_field(character_field: CharacterField) -> CharacterFieldJSON:
    return {
        "id": character_field.id,
        "label": character_field.label,
        "kind": character_field.kind,
        "value": character_field.value,
    }


def encode_character_presets(character_presets: CharacterPresetSelection) -> CharacterPresetSelectionJSON:
    return {"base": character_presets.base_id, "extras": list(character_presets.extra_ids)}


def encode_character(character: Character) -> CharacterJSON:
    validate_document_id(character.id, document_name="character")
    return {
        "schema_version": CHARACTER_SCHEMA_VERSION,
        "id": character.id,
        "name": encode_character_name(character.name_parts) if character.name_parts is not None else None,
        "is_draft": character.is_draft,
        "revision": character.revision,
        "created_at": character.created_at,
        "updated_at": character.updated_at,
        "fields": [encode_character_field(profile_field) for profile_field in character.fields],
        "presets": encode_character_presets(character.presets),
    }
