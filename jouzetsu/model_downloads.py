"""Typed Hugging Face selections and backend-owned download progress."""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import cast
from urllib.parse import urlsplit
from uuid import uuid4

_REPOSITORY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*/[A-Za-z0-9][A-Za-z0-9_.-]*")
QUANTIZATION_PATTERN = r"(?:(?:UD-)?(?:I?Q\d[A-Z0-9_]*|TQ[12]_0)|BF16|F16|F32|F8_E4M3|MXFP4(?:_MOE)?|NVFP4)"
_QUANTIZATION = re.compile(QUANTIZATION_PATTERN)
_OLLAMA_TAG = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,79}")


def _validate_ollama_tag(tag: str | None) -> None:
    if tag is not None and (not isinstance(cast(object, tag), str) or not _OLLAMA_TAG.fullmatch(tag)):
        raise ValueError("invalid Ollama download tag")


def huggingface_repository(source: str) -> str:
    """Accept a public model repository ID or its HTTPS Hub URL."""
    source = source.strip()
    if any(character.isspace() for character in source):
        raise ValueError("Hugging Face repository IDs and URLs cannot contain whitespace.")
    if source.startswith("https://"):
        url = urlsplit(source)
        if url.netloc not in {"huggingface.co", "hf.co"} or url.query or url.fragment:
            raise ValueError("Use a Hugging Face model repository URL without a query or fragment.")
        source = url.path.strip("/")
    if not _REPOSITORY.fullmatch(source) or ".." in source or source.endswith((".", "-")):
        raise ValueError("Use a Hugging Face repository ID (owner/model) or its HTTPS repository URL.")
    return source


def huggingface_model_url(repository: str) -> str:
    """Build the canonical model-card URL from a repository ID or Hub URL."""
    return f"https://huggingface.co/{huggingface_repository(repository)}"


@dataclass(frozen=True, slots=True)
class GGUFVariant:
    quantization: str
    size_bytes: int | None = None
    ollama_tag: str | None = None

    def __post_init__(self) -> None:
        if not _QUANTIZATION.fullmatch(self.quantization):
            raise ValueError("invalid GGUF quantization")
        if self.size_bytes is not None and (type(self.size_bytes) is not int or self.size_bytes <= 0):
            raise ValueError("GGUF size must be a positive integer or unknown")
        _validate_ollama_tag(self.ollama_tag)


@dataclass(frozen=True, slots=True)
class HuggingFaceModel:
    repository: str
    variants: tuple[GGUFVariant, ...]

    def __post_init__(self) -> None:
        if not isinstance(cast(object, self.variants), tuple) or not all(
            isinstance(cast(object, variant), GGUFVariant) for variant in self.variants
        ):
            raise TypeError("GGUF variants must be an immutable tuple of GGUFVariant values")
        if huggingface_repository(self.repository) != self.repository:
            raise ValueError("repository must be a canonical Hugging Face ID")
        if not self.variants or len({variant.quantization for variant in self.variants}) != len(self.variants):
            raise ValueError("a repository requires unique GGUF quantizations")

    def variant(self, quantization: str) -> GGUFVariant:
        for variant in self.variants:
            if variant.quantization == quantization:
                return variant
        raise ValueError("This quantization is unavailable. Check the repository again.")


@dataclass(frozen=True, slots=True)
class ModelDownloadRequest:
    repository: str
    quantization: str
    ollama_tag: str | None = None

    def __post_init__(self) -> None:
        if huggingface_repository(self.repository) != self.repository:
            raise ValueError("repository must be a canonical Hugging Face ID")
        if not _QUANTIZATION.fullmatch(self.quantization):
            raise ValueError("invalid GGUF quantization")
        _validate_ollama_tag(self.ollama_tag)

    @property
    def url(self) -> str:
        return huggingface_model_url(self.repository)

    @property
    def ollama_model(self) -> str:
        tag = self.quantization if self.ollama_tag is None else self.ollama_tag
        _validate_ollama_tag(tag)
        return f"hf.co/{self.repository}:{tag}"


class DownloadPhase(str, Enum):
    STARTING = "starting"
    DOWNLOADING = "downloading"
    PAUSED = "paused"
    FINALIZING = "finalizing"
    CANCELLING = "cancelling"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def active(self) -> bool:
        return self not in {self.COMPLETED, self.FAILED, self.CANCELLED}


@dataclass(frozen=True, slots=True)
class DownloadProgress:
    phase: DownloadPhase = DownloadPhase.STARTING
    downloaded_bytes: int | None = None
    total_bytes: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(cast(object, self.phase), DownloadPhase):
            raise TypeError("download phase must be a DownloadPhase")
        for value in (self.downloaded_bytes, self.total_bytes):
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError("download byte counts must be nonnegative integers or unknown")
        if (
            self.downloaded_bytes is not None
            and self.total_bytes is not None
            and self.downloaded_bytes > self.total_bytes
        ):
            raise ValueError("downloaded bytes cannot exceed the total")


@dataclass(slots=True)
class ModelDownloadJob:
    request: ModelDownloadRequest
    can_cancel: bool
    id: str = field(default_factory=lambda: uuid4().hex)
    progress: DownloadProgress = field(default_factory=DownloadProgress)
    error: str = ""
    task: asyncio.Task[None] | None = None
    started: bool = False
    cancel_requested: bool = False

    def request_cancel(self) -> None:
        if self.cancel_requested:
            return
        self.cancel_requested = True
        if self.started and self.task is not None:
            _ = self.task.cancel()

    @property
    def active(self) -> bool:
        return self.progress.phase.active
