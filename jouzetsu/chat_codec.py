"""Strict codecs for chat documents, transcript messages and image references."""

from __future__ import annotations

from .backend_codec import decode_attribution, decode_inference, encode_attribution, encode_inference
from .backend_models import BackendId, ModelRef
from .document_migrations import migrate_chat
from .image_generation import ImageGeneration, ImageSetting
from .json_codec import JsonDecoder, validate_document_id
from .models import (
    CHAT_SCHEMA_VERSION,
    AspectRatio,
    CharacterChatBinding,
    CharacterChatBindingJSON,
    Chat,
    ChatJSON,
    ChatPromptMode,
    ChatTitleSource,
    ImageAttachment,
    ImageAttachmentJSON,
    ImageCrop,
    ImageCropJSON,
    ImageDraft,
    ImageDraftJSON,
    ImageGenerationJSON,
    ImageMediaType,
    ImageSettingJSON,
    Message,
    MessageJSON,
    Role,
)
from .submissions import Submission


def decode_chat(raw: object) -> Chat:
    decoder = JsonDecoder()
    path = "chat"
    values = decoder.object(migrate_chat(raw), path=path, required=ChatJSON.__required_keys__)
    decoder.raise_if_invalid()
    chat_id = decoder.string(values.get("id"), path=f"{path}.id", default="")
    decoder.construct(lambda: validate_document_id(chat_id, document_name="chat"), path=f"{path}.id")
    title = decoder.string(values.get("title"), path=f"{path}.title", default="")
    title_source = decoder.choice(
        values.get("title_source"), path=f"{path}.title_source", choices=tuple(ChatTitleSource)
    )
    created_at = decoder.timestamp(values.get("created_at"), path=f"{path}.created_at")
    updated_at = decoder.timestamp(values.get("updated_at"), path=f"{path}.updated_at")
    system_prompt = decoder.string(values.get("system_prompt"), path=f"{path}.system_prompt", default="")
    prompt_mode = (
        decoder.choice(values["prompt_mode"], path=f"{path}.prompt_mode", choices=tuple(ChatPromptMode))
        if values.get("prompt_mode") is not None
        else None
    )
    postprocess = decoder.boolean(
        values.get("postprocess_british_spellings"), path=f"{path}.postprocess_british_spellings", default=True
    )
    save_reasoning = decoder.boolean(values.get("save_reasoning"), path=f"{path}.save_reasoning", default=True)
    draft = decoder.string(values.get("draft"), path=f"{path}.draft", default="")
    revision = decoder.integer(values.get("revision"), path=f"{path}.revision", default=0)
    draft_revision = decoder.integer(values.get("draft_revision"), path=f"{path}.draft_revision", default=0)
    decoder.raise_if_invalid()
    draft_images = _decode_images(decoder, values.get("draft_images"), path=f"{path}.draft_images")
    image_draft = _decode_image_draft(decoder, values["image_draft"], path=f"{path}.image_draft")
    character_cast = tuple(
        decode_character_binding(item, path=f"{path}.character_cast[{index}]")
        for index, item in enumerate(decoder.list(values.get("character_cast"), path=f"{path}.character_cast"))
    )
    # Only legacy migration may infer a prompt mode from a character cast.
    if character_cast and prompt_mode is None:
        decoder.issue(f"{path}.prompt_mode", "is required for a character cast")
    messages = [
        decode_message(item, path=f"{path}.messages[{index}]")
        for index, item in enumerate(decoder.list(values.get("messages"), path=f"{path}.messages"))
    ]
    inference = decode_inference(values.get("inference"), path=f"{path}.inference")
    submissions = tuple(
        Submission.from_dict(item, path=f"{path}.submissions[{index}]")
        for index, item in enumerate(decoder.list(values.get("submissions"), path=f"{path}.submissions"))
    )
    chat = decoder.construct(
        lambda: Chat(
            id=chat_id,
            title=title,
            title_source=title_source,
            created_at=created_at,
            updated_at=updated_at,
            system_prompt=system_prompt,
            prompt_mode=prompt_mode,
            postprocess_british_spellings=postprocess,
            save_reasoning=save_reasoning,
            draft=draft,
            draft_images=draft_images,
            image_draft=image_draft,
            character_cast=character_cast,
            messages=messages,
            inference=inference,
            revision=revision,
            draft_revision=draft_revision,
            submissions=submissions,
        ),
        path=path,
    )
    decoder.construct(chat.message_index, path=f"{path}.messages")
    return chat


def _decode_image_draft(decoder: JsonDecoder, raw: object, *, path: str) -> ImageDraft | None:
    if raw is None:
        return None
    values = decoder.object(raw, path=path, required=ImageDraftJSON.__required_keys__)
    backend_id = decoder.string(values.get("backend_id"), path=f"{path}.backend_id", default="")
    model_id = decoder.string(values.get("model_id"), path=f"{path}.model_id", default="")
    prompt = decoder.string(values.get("prompt"), path=f"{path}.prompt", default="")
    revision = decoder.integer(values.get("revision"), path=f"{path}.revision", default=0)
    parameters = tuple(
        (
            decoder.string(key, path=f"{path}.parameters", default=""),
            decoder.string(value, path=f"{path}.parameters.{key}", default=""),
        )
        for key, value in decoder.mapping(values.get("parameters"), path=f"{path}.parameters").items()
    )
    source = _decode_source(values.get("source"), path=path)
    crop = decode_image_crop(values.get("crop"), path=f"{path}.crop")
    locked_ratio = None
    if values.get("locked_ratio") is not None:
        ratio_path = f"{path}.locked_ratio"
        ratio = decoder.string(values["locked_ratio"], path=ratio_path, default="")
        locked_ratio = decoder.construct(lambda: AspectRatio.parse(ratio), path=ratio_path)
    return decoder.construct(
        lambda: ImageDraft(
            ModelRef(BackendId(backend_id), model_id), prompt, revision, parameters, source, locked_ratio, crop
        ),
        path=path,
    )


def _decode_source(raw: object, *, path: str) -> ImageAttachment | None:
    return None if raw is None else decode_image_attachment(raw, path=f"{path}.source")


def decode_image_crop(raw: object, *, path: str = "crop") -> ImageCrop | None:
    if raw is None:
        return None
    decoder = JsonDecoder()
    fields = decoder.object(raw, path=path, required=ImageCropJSON.__required_keys__)

    def coordinate(key: str) -> int:
        return decoder.integer(fields.get(key), path=f"{path}.{key}", default=0)

    left, top = coordinate("left"), coordinate("top")
    width, height = coordinate("width"), coordinate("height")
    return decoder.construct(lambda: ImageCrop(left, top, width, height), path=path)


def encode_image_crop(crop: ImageCrop | None) -> ImageCropJSON | None:
    if crop is None:
        return None
    return {"left": crop.left, "top": crop.top, "width": crop.width, "height": crop.height}


def _decode_generation(decoder: JsonDecoder, raw: object, *, path: str) -> ImageGeneration | None:
    if raw is None:
        return None
    values = decoder.object(raw, path=path, required=ImageGenerationJSON.__required_keys__)
    seconds = decoder.number(values.get("duration_seconds"), path=f"{path}.duration_seconds", default=0)
    settings: list[ImageSetting] = []
    for index, item in enumerate(decoder.list(values.get("settings"), path=f"{path}.settings")):
        location = f"{path}.settings[{index}]"
        fields = decoder.object(item, path=location, required=ImageSettingJSON.__required_keys__)
        key = decoder.string(fields.get("key"), path=f"{location}.key", default="")
        label = decoder.string(fields.get("label"), path=f"{location}.label", default="")
        value = fields.get("value")
        if isinstance(value, str):
            value = decoder.string(value, path=f"{location}.value", default="")
        elif not isinstance(value, (int, float)):
            decoder.issue(f"{location}.value", "must be a scalar")
            continue
        settings.append(ImageSetting(key, label, value))
    source = _decode_source(values.get("source"), path=path)
    crop = decode_image_crop(values.get("crop"), path=f"{path}.crop")
    return decoder.construct(lambda: ImageGeneration(tuple(settings), seconds, source, crop), path=path)


def decode_message(raw: object, *, path: str = "message") -> Message:
    decoder = JsonDecoder()
    values = decoder.object(raw, path=path, required=MessageJSON.__required_keys__)
    decoder.raise_if_invalid()
    message_id = decoder.string(values.get("id"), path=f"{path}.id", default="")
    role: Role = decoder.choice(values.get("role"), path=f"{path}.role", choices=("system", "user", "assistant"))
    content = decoder.string(values.get("content"), path=f"{path}.content", default="")
    reasoning = decoder.string(values.get("reasoning"), path=f"{path}.reasoning", default="")
    created_at = decoder.timestamp(values.get("created_at"), path=f"{path}.created_at")
    updated_at = decoder.timestamp(values.get("updated_at"), path=f"{path}.updated_at")
    decoder.raise_if_invalid()
    images = _decode_images(decoder, values.get("images"), path=f"{path}.images")
    generation = _decode_generation(decoder, values["image_generation"], path=f"{path}.image_generation")
    attributions = tuple(
        decode_attribution(item, path=f"{path}.attributions[{index}]")
        for index, item in enumerate(decoder.list(values.get("attributions"), path=f"{path}.attributions"))
    )
    return decoder.construct(
        lambda: Message(
            id=message_id,
            role=role,
            content=content,
            reasoning=reasoning,
            created_at=created_at,
            updated_at=updated_at,
            images=images,
            attributions=attributions,
            image_generation=generation,
        ),
        path=path,
    )


def decode_character_binding(raw: object, *, path: str = "chat.character") -> CharacterChatBinding:
    decoder = JsonDecoder()
    values = decoder.object(raw, path=path, required=CharacterChatBindingJSON.__required_keys__)
    decoder.raise_if_invalid()
    character_id = decoder.string(values.get("id"), path=f"{path}.id", default="")
    name = decoder.string(values.get("name"), path=f"{path}.name", default="")
    revision = decoder.integer(values.get("revision"), path=f"{path}.revision", default=1)
    return decoder.construct(lambda: CharacterChatBinding(character_id, name, revision), path=path)


def decode_image_attachment(raw: object, *, path: str = "image") -> ImageAttachment:
    decoder = JsonDecoder()
    values = decoder.object(raw, path=path, required=ImageAttachmentJSON.__required_keys__)
    decoder.raise_if_invalid()
    image_id = decoder.string(values.get("id"), path=f"{path}.id", default="")
    name = decoder.string(values.get("name"), path=f"{path}.name", default="")
    media_type = decoder.choice(values.get("media_type"), path=f"{path}.media_type", choices=tuple(ImageMediaType))
    width = decoder.integer(values.get("width"), path=f"{path}.width", default=1)
    height = decoder.integer(values.get("height"), path=f"{path}.height", default=1)
    size_bytes = decoder.integer(values.get("size_bytes"), path=f"{path}.size_bytes", default=1)
    return decoder.construct(lambda: ImageAttachment(image_id, name, media_type, width, height, size_bytes), path=path)


def decode_images(raw: object, *, path: str = "images") -> tuple[ImageAttachment, ...]:
    decoder = JsonDecoder()
    images = _decode_images(decoder, raw, path=path)
    decoder.raise_if_invalid()
    return images


def _decode_images(decoder: JsonDecoder, raw: object, *, path: str) -> tuple[ImageAttachment, ...]:
    return tuple(
        decode_image_attachment(item, path=f"{path}[{index}]")
        for index, item in enumerate(decoder.list(raw, path=path))
    )


def encode_character_binding(character_binding: CharacterChatBinding) -> CharacterChatBindingJSON:
    return {"id": character_binding.id, "name": character_binding.name, "revision": character_binding.revision}


def encode_image_attachment(image_attachment: ImageAttachment) -> ImageAttachmentJSON:
    return {
        "id": image_attachment.id,
        "name": image_attachment.name,
        "media_type": image_attachment.media_type.value,
        "width": image_attachment.width,
        "height": image_attachment.height,
        "size_bytes": image_attachment.size_bytes,
    }


def encode_message(message: Message) -> MessageJSON:
    generation = message.image_generation
    return {
        "id": message.id,
        "role": message.role,
        "content": message.content,
        "reasoning": message.reasoning,
        "images": [encode_image_attachment(image) for image in message.images],
        "created_at": message.created_at,
        "updated_at": message.updated_at,
        "attributions": [encode_attribution(item) for item in message.attributions],
        "image_generation": {
            "source": encode_image_attachment(generation.source) if generation.source else None,
            "crop": encode_image_crop(generation.crop),
            "duration_seconds": generation.duration_seconds,
            "settings": [{"key": item.key, "label": item.label, "value": item.value} for item in generation.settings],
        }
        if generation
        else None,
    }


def encode_chat(chat: Chat) -> ChatJSON:
    validate_document_id(chat.id, document_name="chat")
    return {
        "schema_version": CHAT_SCHEMA_VERSION,
        "id": chat.id,
        "title": chat.title,
        "title_source": chat.title_source,
        "created_at": chat.created_at,
        "updated_at": chat.updated_at,
        "system_prompt": chat.system_prompt,
        "prompt_mode": chat.prompt_mode,
        "postprocess_british_spellings": chat.postprocess_british_spellings,
        "save_reasoning": chat.save_reasoning,
        "draft": chat.draft,
        "draft_images": [encode_image_attachment(image) for image in chat.draft_images],
        "image_draft": {
            "source": encode_image_attachment(chat.image_draft.source) if chat.image_draft.source else None,
            "crop": encode_image_crop(chat.image_draft.crop),
            "backend_id": chat.image_draft.workflow.backend_id,
            "model_id": chat.image_draft.workflow.model_id,
            "prompt": chat.image_draft.prompt,
            "revision": chat.image_draft.revision,
            "parameters": dict(chat.image_draft.parameters),
            "locked_ratio": str(chat.image_draft.locked_ratio) if chat.image_draft.locked_ratio else None,
        }
        if chat.image_draft is not None
        else None,
        "character_cast": [encode_character_binding(binding) for binding in chat.character_cast],
        "messages": [encode_message(message) for message in chat.message_index().values()],
        "inference": encode_inference(chat.inference),
        "revision": chat.revision,
        "draft_revision": chat.draft_revision,
        "submissions": [receipt.to_dict() for receipt in chat.submissions],
    }
