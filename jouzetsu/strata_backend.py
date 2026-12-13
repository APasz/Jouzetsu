"""Native Strata discovery and lifecycle over the shared Chat Completions transport."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import aclosing
from typing import Final, cast, override

from .backend_base import BackendBase
from .backend_http import LOAD_TIMEOUT, UNLOAD_TIMEOUT, json_object, nonnegative_integer, protocol_error
from .backend_models import BackendConfig, validate_model_id
from .backend_protocol import (
    MODEL_UNAVAILABLE_MESSAGE,
    BackendError,
    BackendErrorCategory,
    GenerationRequest,
    ModelDiscovery,
    ModelManagement,
)
from .chat_completions import ChatCompletionsTransport
from .image_storage import ImageStorage
from .runtime import ChatStreamEvent, ModelCapabilities, ModelDescriptor, ModelLoadProgress, ModelReady, ReasoningOption

# These are server-reported dialects, never guesses from model filenames. Unknown
# families retain unknown reasoning support and can use the existing manual override.
_REASONING_OPTIONS: Final[dict[str, tuple[ReasoningOption, ...]]] = {
    "qwen4": ("off", "low", "high", "max"),
    "hy4": ("off", "high", "max"),
    "hy4-flash": ("off", "low", "high", "max"),
    "ling32": ("off", "on"),
    "inkling2": ("off", "low", "medium", "high", "max"),
}


def _parse_model_id(value: object) -> str:
    if not isinstance(value, str):
        raise protocol_error("Strata returned an invalid model id.")
    try:
        validate_model_id(value)
    except ValueError as exc:
        raise protocol_error("Strata returned an invalid model id.") from exc
    return value


class StrataBackend(BackendBase[ChatCompletionsTransport]):
    """Manage the single model configured by a Strata server, excluding aliases."""

    def __init__(self, config: BackendConfig, *, images: ImageStorage | None = None) -> None:
        super().__init__(config.id, ChatCompletionsTransport(config.base_url, images, api_key_env=config.api_key_env))
        self._root = self._transport.base_url.removesuffix("/v1")

    @property
    def model_management(self) -> ModelManagement:
        return self

    @override
    def unload_targets(self, model: ModelDescriptor) -> tuple[str, ...]:
        """The configured model owns its vision worker even after its engine dies."""
        return (model.key,)

    @override
    async def discover_models(self) -> ModelDiscovery:
        health = await self._transport.json_request("GET", f"{self._root}/health")
        assert health is not None
        model_id = _parse_model_id(health.get("model"))
        loaded = health.get("loaded")
        vision = health.get("images")
        family = health.get("family")
        if (
            health.get("service") != "strata"
            or type(loaded) is not bool
            or type(vision) is not bool
            or (family is not None and not isinstance(family, str))
        ):
            raise protocol_error("The endpoint did not return a valid Strata health response.")
        context = nonnegative_integer(health, "max_context")
        if not context:
            raise protocol_error("Strata did not report a valid context length.")
        inventory = await self._transport.json_request("GET", f"{self._transport.base_url}/models")
        assert inventory is not None
        raw_models = inventory.get("data")
        if not isinstance(raw_models, list):
            raise protocol_error("Strata returned an invalid model inventory.")
        canonical: dict[str, object] | None = None
        for raw in cast(list[object], raw_models):
            item = json_object(raw)
            item_id = _parse_model_id(item.get("id"))
            alias_of = item.get("alias_of")
            if alias_of is not None:
                if alias_of != model_id or item_id == model_id:
                    raise protocol_error("Strata returned an ambiguous model identity.")
                continue
            if item_id == model_id:
                if canonical is not None:
                    raise protocol_error("Strata returned an ambiguous model identity.")
                canonical = item
            elif json_object(item.get("architecture")).get("output_modalities") != ["image"]:
                raise protocol_error("Strata's model inventory disagrees with its configured model.")
        if canonical is None:
            if loaded:
                raise protocol_error("Strata's model inventory disagrees with its active model.")
            # Strata omits the configured model after an engine crash. Retain its
            # identity so /v1/load can restart it, including with idle unload off.
        else:
            state = json_object(canonical.get("status")).get("value")
            if not isinstance(state, str) or state not in {"loaded", "unloaded"} or (state == "loaded") != loaded:
                raise protocol_error("Strata's load state changed during discovery. Refresh models and retry.")
        options = _REASONING_OPTIONS.get(family, ()) if isinstance(family, str) else ()
        return ModelDiscovery(
            True,
            (
                ModelDescriptor(
                    key=model_id,
                    display_name=model_id,
                    loaded_instance_ids=(model_id,) if loaded else (),
                    context_length=context,
                    max_context_length=context,
                    architecture=family or "",
                    capabilities=ModelCapabilities(
                        vision=vision,
                        reasoning=True if options else None,
                        reasoning_options=options,
                    ),
                ),
            ),
        )

    async def _model(self, model_id: str) -> ModelDescriptor:
        validate_model_id(model_id)
        discovery = await self.discover_models()
        model = next((model for model in discovery.models if model.key == model_id), None)
        if model is None:
            raise BackendError(BackendErrorCategory.INCOMPATIBLE, MODEL_UNAVAILABLE_MESSAGE)
        return model

    @staticmethod
    def _ready(model: ModelDescriptor) -> ModelReady:
        return ModelReady(model.key, model.display_name, model.context_length or 0, model.key)

    async def _set_loaded(self, model_id: str, *, loaded: bool) -> ModelDescriptor:
        action = "load" if loaded else "unload"
        response = await self._transport.json_request(
            "POST",
            f"{self._transport.base_url}/{action}",
            payload={"model": model_id},
            timeout=LOAD_TIMEOUT if loaded else UNLOAD_TIMEOUT,
            failure=BackendErrorCategory.LOAD_FAILURE,
        )
        assert response is not None
        if (
            response.get("service") != "strata"
            or response.get("model") != model_id
            or response.get("loaded") is not loaded
            or response.get("status") not in (("loaded",) if loaded else ("unloaded", "not loaded"))
        ):
            raise BackendError(
                BackendErrorCategory.LOAD_FAILURE, f"Strata did not confirm the requested model {action}."
            )
        model = await self._model(model_id)
        if model.is_loaded != loaded:
            raise BackendError(
                BackendErrorCategory.LOAD_FAILURE, f"Strata did not retain the requested model {action}."
            )
        return model

    async def load_model(self, model_id: str) -> AsyncGenerator[ModelLoadProgress | ModelReady]:
        model = await self._model(model_id)
        if not model.is_loaded:
            yield ModelLoadProgress(None)
            model = await self._set_loaded(model_id, loaded=True)
        yield self._ready(model)

    async def unload_model(self, instance_id: str) -> None:
        _ = await self._model(instance_id)
        # Unload also releases an orphaned vision encoder after an engine crash.
        _ = await self._set_loaded(instance_id, loaded=False)

    async def stream(self, request: GenerationRequest) -> AsyncGenerator[ChatStreamEvent]:
        request.validate_backend(self.id)
        model = await self._model(request.model.model_id)
        if not model.is_loaded:
            raise BackendError(BackendErrorCategory.INCOMPATIBLE, "The selected Strata model is not loaded.")
        if any(message.images for message in request.messages) and model.capabilities.vision is not True:
            raise BackendError(BackendErrorCategory.INCOMPATIBLE, "Strata's vision support is no longer available.")
        async with aclosing(self._transport.stream(request, self._ready(model), native=True)) as events:
            async for event in events:
                yield event
