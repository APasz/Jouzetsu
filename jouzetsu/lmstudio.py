"""LM Studio native model inventory decoding and URL handling."""

from __future__ import annotations

import logging
import math
from typing import Literal, cast
from urllib.parse import SplitResult, urlsplit, urlunsplit

from .runtime import (
    MODEL_FORMATS,
    REASONING_OPTIONS,
    ModelCapabilities,
    ModelDescriptor,
    ModelFormat,
    ModelInstanceDescriptor,
    ReasoningOption,
)

log = logging.getLogger(__name__)


def _as_object_mapping(raw: object) -> dict[str, object] | None:
    """Return a string-keyed object after validating an external JSON value."""
    if not isinstance(raw, dict):
        return None
    mapping: dict[object, object] = cast(dict[object, object], raw)
    if not all(isinstance(key, str) for key in mapping):
        return None
    return cast(dict[str, object], mapping)


def _optional_int(mapping: dict[str, object] | None, key: str) -> int | None:
    if mapping is None:
        return None
    value: object | None = mapping.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _optional_bool(mapping: dict[str, object] | None, key: str) -> bool | None:
    if mapping is None:
        return None
    value: object | None = mapping.get(key)
    return value if isinstance(value, bool) else None


def lmstudio_server_root(base_url: str) -> str:
    """Remove a configured compatibility API suffix from a server URL."""
    parsed: SplitResult = urlsplit(base_url)
    path: str = parsed.path.rstrip("/")
    for suffix in ("/api/v1", "/v1"):
        if path.endswith(suffix):
            path = path[: -len(suffix)]
            break
    return urlunsplit((parsed.scheme, parsed.netloc, path, "", "")).rstrip("/")


def parse_model_inventory(payload: dict[str, object] | None) -> tuple[ModelDescriptor, ...]:
    """Decode native inventory metadata independently of HTTP transport."""

    if payload is None:
        raise ValueError("Model query returned an invalid response")
    raw_models: object | None = payload.get("models")
    if not isinstance(raw_models, list):
        raise TypeError("Model query returned an invalid response")

    inventory: list[ModelDescriptor] = []
    instance_ids: set[str] = set()
    for raw_model in cast(list[object], raw_models):
        model: dict[str, object] | None = _as_object_mapping(raw_model)
        if model is None or not isinstance(model.get("type"), str):
            raise ValueError("Model inventory contains an invalid entry")
        if model.get("type") != "llm":
            continue
        key: object | None = model.get("key")
        display_name: object | None = model.get("display_name")
        if not isinstance(key, str) or not key.strip() or key != key.strip() or not isinstance(display_name, str):
            raise ValueError("Model inventory contains an invalid model identity")
        raw_instances: object | None = model.get("loaded_instances")
        if raw_instances is not None and not isinstance(raw_instances, list):
            raise ValueError("Model inventory contains invalid instances")
        instances: list[object] = cast(list[object], raw_instances) if isinstance(raw_instances, list) else []
        loaded_instances: list[ModelInstanceDescriptor] = []
        for raw_instance in instances:
            instance: dict[str, object] | None = _as_object_mapping(raw_instance)
            if instance is None:
                raise ValueError("Model inventory contains an invalid instance")
            instance_id: object | None = instance.get("id")
            if not isinstance(instance_id, str) or not instance_id.strip() or instance_id != instance_id.strip():
                raise ValueError("Model inventory contains an invalid instance identity")
            if instance_id in instance_ids:
                raise ValueError("Model inventory contains a duplicate instance identity")
            instance_ids.add(instance_id)
            loaded_instances.append(_model_instance_descriptor(instance_id, instance))
        context_length = next(
            (item.context_length for item in loaded_instances if item.context_length is not None), None
        )
        max_context_length: object | None = model.get("max_context_length")
        publisher: object | None = model.get("publisher")
        architecture: object | None = model.get("architecture")
        quantization: dict[str, object] | None = _as_object_mapping(model.get("quantization"))
        quantization_name: object | None = quantization.get("name") if quantization is not None else None
        bits_per_weight: object | None = quantization.get("bits_per_weight") if quantization is not None else None
        size_bytes: object | None = model.get("size_bytes")
        params_string: object | None = model.get("params_string")
        model_format: object | None = model.get("format")
        description: object | None = model.get("description")
        raw_variants: object | None = model.get("variants")
        variants: list[str] = (
            [item for item in cast(list[object], raw_variants) if isinstance(item, str)]
            if isinstance(raw_variants, list)
            else []
        )
        selected_variant: object | None = model.get("selected_variant")
        inventory.append(
            ModelDescriptor(
                key=key,
                display_name=display_name,
                loaded_instance_ids=tuple(instance.id for instance in loaded_instances),
                loaded_instances=tuple[ModelInstanceDescriptor, ...](loaded_instances),
                context_length=context_length,
                max_context_length=max_context_length if isinstance(max_context_length, int) else None,
                auto_unload_minutes=_first_auto_unload_minutes(model, instances),
                publisher=publisher if isinstance(publisher, str) else "",
                architecture=architecture if isinstance(architecture, str) else "",
                quantization_name=quantization_name if isinstance(quantization_name, str) else "",
                bits_per_weight=float(bits_per_weight)
                if isinstance(bits_per_weight, int | float) and not isinstance(bits_per_weight, bool)
                else None,
                size_bytes=size_bytes if isinstance(size_bytes, int) else None,
                params_string=params_string if isinstance(params_string, str) else "",
                format=_model_format(model_format),
                capabilities=_model_capabilities(model),
                description=description if isinstance(description, str) else "",
                variants=tuple[str, ...](variants),
                selected_variant=selected_variant if isinstance(selected_variant, str) else "",
            )
        )
    log.debug(
        "retrieved LM Studio model inventory model_count=%d loaded_instance_count=%d",
        len(inventory),
        sum(len(model.loaded_instance_ids) for model in inventory),
    )
    return tuple[ModelDescriptor, ...](inventory)


def _model_instance_descriptor(instance_id: str, instance: dict[str, object]) -> ModelInstanceDescriptor:
    config: dict[str, object] | None = _as_object_mapping(instance.get("config"))
    return ModelInstanceDescriptor(
        id=instance_id,
        context_length=_optional_int(config, "context_length"),
        eval_batch_size=_optional_int(config, "eval_batch_size"),
        parallel=_optional_int(config, "parallel"),
        flash_attention=_optional_bool(config, "flash_attention"),
        num_experts=_optional_int(config, "num_experts"),
        offload_kv_cache_to_gpu=_optional_bool(config, "offload_kv_cache_to_gpu"),
        auto_unload_minutes=_first_auto_unload_minutes({}, [instance]),
    )


def _model_format(raw: object) -> ModelFormat | None:
    if raw in MODEL_FORMATS:
        return raw
    return None


def _model_capabilities(model: dict[str, object]) -> ModelCapabilities:
    capabilities: dict[str, object] | None = _as_object_mapping(model.get("capabilities"))
    if capabilities is None:
        return ModelCapabilities()
    reasoning: dict[str, object] | None = _as_object_mapping(capabilities.get("reasoning"))
    reasoning_options: tuple[ReasoningOption, ...] = ()
    reasoning_default: object | None = None
    if reasoning is not None:
        raw_allowed_options: object | None = reasoning.get("allowed_options")
        if isinstance(raw_allowed_options, list):
            reasoning_options = tuple(
                option for option in cast(list[object], raw_allowed_options) if option in REASONING_OPTIONS
            )
        reasoning_default = reasoning.get("default")
    return ModelCapabilities(
        vision=_optional_bool(capabilities, "vision"),
        trained_for_tool_use=_optional_bool(capabilities, "trained_for_tool_use"),
        reasoning=True if reasoning is not None else _optional_bool(capabilities, "reasoning"),
        reasoning_options=reasoning_options,
        reasoning_default=reasoning_default if reasoning_default in REASONING_OPTIONS else None,
    )


def _first_auto_unload_minutes(model: dict[str, object], instances: list[object]) -> int | None:
    for raw_value in (
        model.get("ttl"),
        model.get("idle_ttl_seconds"),
        model.get("auto_unload_seconds"),
    ):
        minutes = _ttl_minutes(raw_value)
        if minutes is not None:
            return minutes
    for raw_instance in instances:
        instance: dict[str, object] | None = _as_object_mapping(raw_instance)
        if instance is None:
            continue
        for raw_value in (
            instance.get("ttl"),
            instance.get("idle_ttl_seconds"),
            instance.get("auto_unload_seconds"),
        ):
            minutes = _ttl_minutes(raw_value)
            if minutes is not None:
                return minutes
        config: dict[str, object] | None = _as_object_mapping(instance.get("config"))
        if config is None:
            continue
        for raw_value in (
            config.get("ttl"),
            config.get("idle_ttl_seconds"),
            config.get("auto_unload_seconds"),
        ):
            minutes = _ttl_minutes(raw_value)
            if minutes is not None:
                return minutes
    return None


def _ttl_minutes(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Model inventory contains an invalid TTL")
    return max(1, math.ceil(value / 60)) if value > 0 else None


def reasoning_effort(
    option: ReasoningOption,
) -> Literal["none", "low", "medium", "high", "max"]:
    """Translate LM Studio's binary choices to its OpenAI-compatible vocabulary."""
    if option == "off":
        return "none"
    if option == "on":
        return "medium"
    return option
