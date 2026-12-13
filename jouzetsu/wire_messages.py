"""Shared full-history messages and reasoning vocabulary for inference protocols."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, TypedDict

from .backend_protocol import BackendError, BackendErrorCategory, InferenceMessage
from .image_storage import ImageStorage, image_source_key
from .models import ImageMediaType, Role
from .runtime import ReasoningOption


def reasoning_effort(option: ReasoningOption) -> Literal["none", "low", "medium", "high", "max"]:
    """Translate binary reasoning controls to the OpenAI effort vocabulary."""
    if option == "off":
        return "none"
    if option == "on":
        return "medium"
    return option


class TextPart(TypedDict):
    type: Literal["text"]
    text: str


class ImageURL(TypedDict):
    url: str


class ImagePart(TypedDict):
    type: Literal["image_url"]
    image_url: ImageURL


class WireMessage(TypedDict):
    role: Role
    content: str | list[TextPart | ImagePart]


def build_messages(messages: Sequence[InferenceMessage], images: ImageStorage | None) -> list[WireMessage]:
    """Keep every role and image in order; never merge a backend's input turns."""

    result: list[WireMessage] = []
    image_urls: dict[tuple[str, ImageMediaType, int], str] = {}
    for message in messages:
        if not message.images:
            result.append({"role": message.role, "content": message.content})
            continue
        if images is None:
            raise BackendError(BackendErrorCategory.INCOMPATIBLE, "Image storage is unavailable.")
        parts: list[TextPart | ImagePart] = []
        if message.content:
            parts.append(TextPart(type="text", text=message.content))
        for attachment in message.images:
            key = image_source_key(attachment)
            url = image_urls.get(key)
            if url is None:
                try:
                    url = images.data_url(attachment)
                except (OSError, ValueError) as exc:
                    raise BackendError(
                        BackendErrorCategory.INCOMPATIBLE,
                        "An image original is missing or damaged.",
                    ) from exc
                image_urls[key] = url
            parts.append(ImagePart(type="image_url", image_url={"url": url}))
        result.append({"role": message.role, "content": parts})
    return result
