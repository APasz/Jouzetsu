"""Narrow transport contracts; job ownership and prompt assembly stay in core."""

from __future__ import annotations

import math
import time
from collections.abc import AsyncGenerator, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from types import MappingProxyType
from typing import Final, Literal, Protocol, cast, runtime_checkable

from .backend_models import BackendId, ModelRef, validate_model_descriptor
from .image_generation import ImageGeneration, ImageInputs, WorkflowParameter, validate_image_inputs
from .model_downloads import DownloadProgress, ModelDownloadRequest
from .models import ImageAttachment, ImageCrop, Role, validate_image_references, validate_image_source
from .runtime import (
    REASONING_OPTIONS,
    ChatStreamEvent,
    ModelCapabilities,
    ModelDescriptor,
    ModelLoadProgress,
    ModelReady,
    ReasoningOption,
)
from .sampling import (
    DEFAULT_SAMPLING,
    ParameterName,
    ParameterSupport,
    SamplingParameters,
)


class BackendReachability(str, Enum):
    UNKNOWN = "unknown"
    ONLINE = "online"
    OFFLINE = "offline"
    STALE = "stale"


class ModelAvailability(str, Enum):
    UNKNOWN = "unknown"
    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"


MODEL_UNAVAILABLE_MESSAGE: Final[str] = "Model unavailable. Refresh models or choose another."


@dataclass(frozen=True, slots=True)
class BackendHealth:
    state: BackendReachability = BackendReachability.UNKNOWN
    checked_at: datetime | None = None

    def __post_init__(self) -> None:
        if not isinstance(cast(object, self.state), BackendReachability):
            raise TypeError("health state must be a BackendReachability")
        if self.checked_at is not None and self.checked_at.utcoffset() is None:
            raise ValueError("health timestamps must include a timezone")
        if self.state is not BackendReachability.UNKNOWN and self.checked_at is None:
            raise ValueError("observed or stale health requires a check timestamp")


class BackendErrorCategory(str, Enum):
    OFFLINE = "offline"
    LOAD_FAILURE = "load_failure"
    DOWNLOAD_FAILURE = "download_failure"
    DELETE_FAILURE = "delete_failure"
    TIMEOUT = "timeout"
    INCOMPATIBLE = "incompatible"
    PROTOCOL = "protocol"
    OTHER = "other"


class BackendError(RuntimeError):
    """An adapter error with a safe explanation, never an HTTP response body."""

    def __init__(self, category: BackendErrorCategory, message: str) -> None:
        if not isinstance(cast(object, category), BackendErrorCategory):
            raise TypeError("backend error category must be a BackendErrorCategory")
        if not message.strip():
            raise ValueError("backend errors require an explanation")
        self.category: BackendErrorCategory = category
        super().__init__(message)

    def detached(self) -> BackendError:
        """Retain safe diagnostics without keeping request frames or exception chains."""
        return BackendError(self.category, str(self))


class UnsafeContextError(BackendError):
    """The backend cannot confirm that it preserved the full conversation."""

    def __init__(self) -> None:
        super().__init__(
            BackendErrorCategory.INCOMPATIBLE,
            "LM Studio did not confirm that conversation truncation is disabled. "
            "Responses generation was blocked to preserve the full history.",
        )


@dataclass(frozen=True, slots=True)
class InferenceMessage:
    """One ordered prompt entry, including original image references."""

    role: Role
    content: str
    images: tuple[ImageAttachment, ...] = ()

    def __post_init__(self) -> None:
        if self.role not in {"system", "user", "assistant"}:
            raise ValueError("invalid inference message role")
        if not self.content and not self.images:
            raise ValueError("inference messages cannot be empty")
        validate_image_references(self.images)
        if self.images and self.role != "user":
            raise ValueError("only user messages can contain images")


@dataclass(frozen=True, slots=True)
class GenerationRequest:
    """Immutable prepared input; adapters never receive a mutable chat or config."""

    model: ModelRef
    messages: tuple[InferenceMessage, ...]
    capabilities: ModelCapabilities
    parameter_support: ParameterSupport
    parameters: SamplingParameters = DEFAULT_SAMPLING
    reasoning: ReasoningOption | None = None
    image_inputs: ImageInputs = ()
    image_source: ImageAttachment | None = None
    image_crop: ImageCrop | None = None

    def __post_init__(self) -> None:
        validate_image_inputs(self.image_inputs)
        validate_image_source(self.image_source, self.image_crop)
        if self.reasoning is not None and self.reasoning not in REASONING_OPTIONS:
            raise ValueError("unknown reasoning option")
        if not isinstance(cast(object, self.messages), tuple) or not all(
            isinstance(cast(object, message), InferenceMessage) for message in self.messages
        ):
            raise TypeError("request messages must be an immutable tuple of InferenceMessage values")
        if not self.messages:
            raise ValueError("generation requires at least one prompt message")
        if any(message.images for message in self.messages) and self.capabilities.vision is not True:
            raise BackendError(
                BackendErrorCategory.INCOMPATIBLE,
                "The selected model is not known to support images.",
            )

    def validate_backend(self, backend_id: BackendId) -> None:
        """Adapters must reject cross-backend requests before transport begins."""

        if self.model.backend_id != backend_id:
            raise BackendError(
                BackendErrorCategory.INCOMPATIBLE,
                "The request belongs to a different backend.",
            )

    @property
    def wire_parameters(self) -> dict[ParameterName, float | int]:
        return self.parameter_support.restrict_by(self.capabilities.parameters).wire_values(self.parameters)


@dataclass(frozen=True, slots=True)
class ModelDiscovery:
    """An unsupported discovery endpoint differs from a supported empty inventory."""

    supported: bool
    models: tuple[ModelDescriptor, ...] = ()
    server_version: str | None = None
    warnings: tuple[str, ...] = ()
    workflow_parameters: Mapping[str, tuple[WorkflowParameter, ...]] = field(
        default_factory=dict[str, tuple[WorkflowParameter, ...]], hash=False
    )
    models_by_id: Mapping[str, ModelDescriptor] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.server_version is not None and (
            not isinstance(cast(object, self.server_version), str)
            or not self.server_version
            or any(character.isspace() for character in self.server_version)
        ):
            raise ValueError("server version must be nonempty text without whitespace")
        if type(self.supported) is not bool:
            raise TypeError("discovery support must be boolean")
        if not isinstance(cast(object, self.warnings), tuple) or not all(
            isinstance(cast(object, warning), str) and warning.strip() for warning in self.warnings
        ):
            raise TypeError("discovery warnings must be a tuple of nonempty messages")
        if not isinstance(cast(object, self.models), tuple) or not all(
            isinstance(cast(object, model), ModelDescriptor) for model in self.models
        ):
            raise TypeError("discovery models must be an immutable tuple of descriptors")
        if not self.supported and self.models:
            raise ValueError("unsupported discovery cannot return model metadata")
        for model in self.models:
            validate_model_descriptor(model)
        by_id = {model.key: model for model in self.models}
        if len(by_id) != len(self.models):
            raise ValueError("discovery returned duplicate model ids")
        if not self.workflow_parameters.keys() <= by_id.keys():
            raise ValueError("workflow controls must belong to discovered models")
        for parameters in self.workflow_parameters.values():
            if not isinstance(cast(object, parameters), tuple) or not all(
                isinstance(cast(object, item), WorkflowParameter) for item in parameters
            ):
                raise TypeError("workflow controls must be immutable tuples of parameters")
        object.__setattr__(self, "models_by_id", MappingProxyType(by_id))
        object.__setattr__(self, "workflow_parameters", MappingProxyType(dict(self.workflow_parameters)))

    def is_loaded(self, model_id: str) -> bool:
        model = self.models_by_id.get(model_id)
        return model is not None and model.is_loaded


class ModelManagement(Protocol):
    """Optional native operations, scoped to the adapter's backend identity."""

    async def is_model_loaded(self, model_id: str) -> bool: ...

    def unload_targets(self, model: ModelDescriptor) -> tuple[str, ...]:
        """Return native targets, including auxiliary resources of an unloaded model."""
        ...

    def load_model(self, model_id: str) -> AsyncGenerator[ModelLoadProgress | ModelReady]: ...

    async def unload_model(self, instance_id: str) -> None: ...


class ModelDownloads(Protocol):
    """Optional transfers owned by the inference server, independent of loading."""

    @property
    def supports_download_cancellation(self) -> bool: ...

    def download_model(self, request: ModelDownloadRequest) -> AsyncGenerator[DownloadProgress]: ...


class ModelDeletion(Protocol):
    """Optional removal of model files from the inference server's storage."""

    async def delete_model(self, model_id: str) -> None: ...


@runtime_checkable
class MemoryRelease(Protocol):
    """Optional server-wide cache release, distinct from unloading a chat model."""

    async def is_idle(self) -> bool: ...

    async def free_memory(self) -> None: ...


@dataclass(frozen=True, slots=True)
class QueueJob:
    """Public metadata for one server job, including the local workflow when known."""

    id: str
    running: bool
    priority: float
    submitted_at: float | None = None
    workflow: str | None = None


@runtime_checkable
class QueueInspection(Protocol):
    """Read the server's active and pending jobs in execution order."""

    async def queue_jobs(self) -> tuple[QueueJob, ...]: ...


@dataclass(frozen=True, slots=True)
class ImagePreview:
    """An ephemeral, job-scoped preview. Never enters the attachment store."""

    media_type: Literal["image/jpeg", "image/png"]
    data: bytes = field(repr=False)


class ImageOperation(Enum):
    """Work reported within a running image job."""

    PREPARING = "Preparing"
    LOADING = "Loading"
    ENCODING = "Encoding"
    SAMPLING = "Sampling"
    DECODING = "Decoding"
    RESIZING = "Resizing"
    UPSCALING = "Upscaling"
    SAVING = "Saving"
    PROCESSING = "Processing"


@dataclass(frozen=True, slots=True)
class ImageProgress:
    """A job snapshot with monotonic timestamps for the current stage only."""

    stage: Literal["uploading", "pending", "running", "downloading"]
    position: int | None = None
    operation: ImageOperation | None = None
    steps: tuple[int, int] | None = None
    preview: ImagePreview | None = None
    stage_started_at: float = field(default_factory=time.monotonic)
    estimated_end_at: float | None = None

    def __post_init__(self) -> None:
        if type(self.stage_started_at) not in (int, float) or not math.isfinite(self.stage_started_at):
            raise ValueError("invalid image stage start time")
        if self.position is not None and (
            self.stage != "pending" or type(self.position) is not int or self.position < 1
        ):
            raise ValueError("invalid image queue position")
        if self.stage != "running" and (self.operation is not None or self.preview is not None):
            raise ValueError("image operations and previews require a running job")
        if self.steps is not None:
            step, total = self.steps
            if self.operation is None:
                raise ValueError("image steps require an operation")
            if type(step) is not int or type(total) is not int or total <= 0 or not 0 <= step <= total:
                raise ValueError("invalid image step progress")
        if self.estimated_end_at is not None and (
            self.steps is None
            or not 0 < self.steps[0] < self.steps[1]
            or type(self.estimated_end_at) not in (int, float)
            or not math.isfinite(self.estimated_end_at)
            or self.estimated_end_at <= self.stage_started_at
        ):
            raise ValueError("an image estimate requires an unfinished step and a finite end time after the start")


@dataclass(frozen=True, slots=True)
class ImageResult:
    """Terminal event for a completed, locally stored image batch."""

    images: tuple[ImageAttachment, ...]
    generation: ImageGeneration

    def __post_init__(self) -> None:
        validate_image_references(self.images)
        if not self.images:
            raise ValueError("image generation must return at least one image")
        if not isinstance(cast(object, self.generation), ImageGeneration):
            raise TypeError("generated images require generation metadata")


type BackendEvent = ChatStreamEvent | ImageProgress | ImageResult


@dataclass(frozen=True, slots=True)
class PreparedImage:
    """Lazy image generation and the size of its pending gallery."""

    stream: AsyncGenerator[ImageProgress | ImageResult]
    batch_size: int

    def __post_init__(self) -> None:
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("image batch size must be a positive integer")


@runtime_checkable
class ImagePreparation(Protocol):
    """Capture a lazy stream and its estimated image count from the same workflow."""

    def prepare_image(self, request: GenerationRequest) -> PreparedImage: ...


class InferenceBackend(Protocol):
    @property
    def id(self) -> BackendId: ...

    @property
    def model_management(self) -> ModelManagement | None: ...

    @property
    def model_downloads(self) -> ModelDownloads | None: ...

    @property
    def model_deletion(self) -> ModelDeletion | None: ...

    async def probe(self) -> BackendHealth: ...

    async def discover_models(self) -> ModelDiscovery: ...

    def stream(self, request: GenerationRequest) -> AsyncGenerator[BackendEvent]: ...

    async def close(self) -> None: ...
