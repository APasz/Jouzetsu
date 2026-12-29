"""Discover and bind the editable inputs of a ComfyUI API workflow."""

from __future__ import annotations

import json
import math
from collections.abc import Container
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final, NotRequired, TypedDict, cast

from .backend_http import json_object
from .backend_models import validate_model_id
from .backend_protocol import BackendError, BackendErrorCategory
from .image_generation import (
    NEGATIVE_KEY,
    SEED_KEY,
    SEED_PARAMETER,
    SOURCE_KEY,
    SOURCE_PARAMETER,
    Dimension,
    ImageInputs,
    ImageSetting,
    ParameterValue,
    WorkflowParameter,
)
from .image_storage import ImageLimits
from .json_codec import unique_object

_PROMPT_KEY: Final = "prompt"
_PLACEHOLDERS: Final = {"{{" + key + "}}": key for key in (_PROMPT_KEY, SEED_KEY, NEGATIVE_KEY, SOURCE_KEY)}


class Node(TypedDict):
    class_type: str
    inputs: dict[str, object]
    _meta: NotRequired[dict[str, object]]


type Graph = dict[str, Node]
type Bindings = dict[str, dict[str, str]]
type _Target = tuple[str, str]


@dataclass(frozen=True, slots=True)
class _Range:
    label: str
    minimum: int
    maximum: int
    step: int | None = None
    dimension: Dimension | None = None
    is_batch_size: bool = False


def _shared_range(presets: list[_Range]) -> _Range | None:
    """Intersect automatic limits before applying the primitive's explicit overrides."""
    if not presets:
        return None
    first = presets[0]
    if len(presets) == 1 or all(item == first for item in presets):
        return first
    # Only dimensions have automatic increments, all on the same 8 or 16 pixel grid.
    strict = max(presets, key=lambda item: item.step or 1)
    if all(item.dimension is not None for item in presets):
        if all(item.dimension == first.dimension for item in presets):
            return strict
        return replace(strict, label="Size", dimension=None)
    return _Range(
        " / ".join(sorted({item.label for item in presets})),
        max(item.minimum for item in presets),
        min(item.maximum for item in presets),
        strict.step,
    )


_DIMENSIONS: Final = {"width": _Range("Width", 64, 4096, 8, "width"), "height": _Range("Height", 64, 4096, 8, "height")}
_BATCH_SIZE: Final = _Range("Batch size", 1, ImageLimits().max_images_per_message, is_batch_size=True)
_LATENT: Final = {**_DIMENSIONS, "batch_size": _BATCH_SIZE}
_LATENT_16: Final = {**_LATENT, **{key: replace(value, step=16) for key, value in _DIMENSIONS.items()}}
_STEPS: Final = _Range("Steps", 1, 150)
_SAMPLING: Final = {"steps": _STEPS, "cfg": _Range("CFG", 0, 100), "denoise": _Range("Denoise", 0, 1)}
_COMMON: Final = {
    "EmptyLatentImage": _LATENT,
    "EmptySD3LatentImage": _LATENT_16,
    "EmptyFlux2LatentImage": _LATENT_16,
    "ImageScale": _DIMENSIONS,
    "RepeatLatentBatch": {"amount": _BATCH_SIZE},
    "Flux2Scheduler": {**_DIMENSIONS, "steps": _STEPS},
    "KSampler": _SAMPLING,
    "KSamplerAdvanced": _SAMPLING,
    "BasicScheduler": {"steps": _STEPS, "denoise": _SAMPLING["denoise"]},
}
_ALLOWED_FIELDS: Final = frozenset({"label", "min", "max", "step", "choices"})


def _parameter(
    key: str, name: str, value: object, options: dict[str, object], preset: _Range | None, source_scale_step: int | None
) -> WorkflowParameter:
    if options.keys() - _ALLOWED_FIELDS or type(value) not in (int, float, str, bool):
        raise ValueError("invalid workflow control or non-literal input")
    default_label = "Megapixels" if source_scale_step else name.replace("_", " ").title()
    label = options.get("label", preset.label if preset else default_label)
    choices = options.get("choices", [])
    if "choices" in options and not isinstance(value, str):
        raise ValueError("only text parameters support choices")
    if not isinstance(label, str) or not isinstance(choices, list):
        raise TypeError("invalid workflow control label or choices")

    def limit(field: str, fallback: int | None) -> int | float | None:
        number = options.get(field, fallback)
        if number is None and field not in options:
            return None
        if type(number) is int or (type(value) is float and type(number) is float):
            return number
        raise ValueError("invalid workflow control bound")

    step = preset.step if preset else None
    if step is None and type(value) is int:
        step = 1
    return WorkflowParameter(
        key,
        label,
        cast(ParameterValue, value),
        limit("min", preset.minimum if preset else None),
        limit("max", preset.maximum if preset else None),
        limit("step", step),
        tuple(cast(list[str], choices)),
        dimension=preset.dimension if preset and type(value) is int else None,
        source_scale_step=source_scale_step if type(value) is float else None,
        is_batch_size=preset is not None and preset.is_batch_size and type(value) is int,
    )


def _first_output(value: object) -> str | None:
    """Return the upstream node ID for an edge from its first output."""
    if isinstance(value, list):
        link = cast(list[object], value)
        if len(link) == 2 and isinstance(link[0], str) and type(link[1]) is int and link[1] == 0:
            return link[0]
    return None


def _source_scale_step(graph: Graph, node_id: str, controls: Container[_Target]) -> int | None:
    """Estimate output size only for a fixed increment and the unresized source."""
    node = graph[node_id]
    multiple = 1
    if "resolution_steps" in node["inputs"]:
        target = _literal_target(graph, node_id, "resolution_steps")
        if target is None or target in controls:
            return None
        owner, name = target
        multiple = graph[owner]["inputs"][name]
        if type(multiple) is not int or multiple < 1:
            return None

    def image_input(target: Node) -> Node | None:
        upstream = _first_output(target["inputs"].get("image"))
        return graph.get(upstream) if upstream is not None else None

    source = image_input(node)
    if source and source["class_type"] == "JoinImageWithAlpha":
        source = image_input(source)
    image = source["inputs"].get("image") if source else None
    return multiple if isinstance(image, str) and _PLACEHOLDERS.get(image) == SOURCE_KEY else None


def _literal_target(graph: Graph, node_id: str, name: str) -> _Target | None:
    """Follow shared primitive values without replacing or breaking graph edges."""
    value = graph[node_id]["inputs"].get(name)
    if type(value) in (int, float):
        return node_id, name
    if (
        (upstream := _first_output(value)) is not None
        and (source := graph.get(upstream))
        and source["class_type"] in ("PrimitiveInt", "PrimitiveFloat")
        and type(source["inputs"].get("value")) in (int, float)
    ):
        return upstream, "value"
    return None


def _compile_workflow(graph: Graph) -> Workflow:
    """Resolve shared inputs once and strip local control definitions from the API graph."""
    bindings: Bindings = {}
    targets: dict[_Target, list[_Range]] = {}
    batch_targets: set[_Target] = set()
    overrides: dict[_Target, dict[str, object] | None] = {}
    scalers: dict[_Target, str | None] = {}
    placeholders: set[str] = set()
    negative_default: str | None = None
    for node_id, node in graph.items():
        inputs = node["inputs"]
        metadata = json_object(node.get("_meta", {}))
        controls = json_object(metadata.pop("jouzetsu", {}))
        for name, value in inputs.items():
            if not isinstance(value, str) or (key := _PLACEHOLDERS.get(value)) is None:
                continue
            if key == SOURCE_KEY and (node["class_type"] != "LoadImage" or name != "image"):
                raise ValueError("image binding requires LoadImage.image")
            if key == NEGATIVE_KEY and name in controls:
                options = json_object(controls.pop(name))
                default = options.get("default")
                if negative_default is not None or options.keys() != {"default"} or not isinstance(default, str):
                    raise ValueError("define one text default for the negative prompt")
                negative_default = default
            bindings.setdefault(node_id, {})[name] = key
            placeholders.add(key)
        if node["class_type"] == "ImageScaleToTotalPixels" and (
            target := _literal_target(graph, node_id, "megapixels")
        ):
            # A shared control can drive several scalers with different inputs or step sizes.
            scalers[target] = node_id if target not in scalers else None
        for name, preset in _COMMON.get(node["class_type"], {}).items():
            if target := _literal_target(graph, node_id, name):
                targets.setdefault(target, []).append(preset)
                if preset.is_batch_size:
                    batch_targets.add(target)
        for name, options in controls.items():
            if name not in inputs or name in bindings.get(node_id, {}):
                raise ValueError("custom controls require an existing literal input")
            target = _literal_target(graph, node_id, name) or (node_id, name)
            if target in overrides:
                raise ValueError("multiple control definitions for the same input")
            overrides[target] = None if options is False else json_object(options)
            targets.setdefault(target, [])
    if _PROMPT_KEY not in placeholders:
        raise ValueError("missing prompt binding")

    parameters: list[WorkflowParameter] = []
    if SOURCE_KEY in placeholders:
        parameters.append(SOURCE_PARAMETER)
    if NEGATIVE_KEY in placeholders:
        parameters.append(WorkflowParameter(NEGATIVE_KEY, "Negative prompt", negative_default or ""))
    for target, options in overrides.items():
        if options is None:
            del targets[target]
    for target, presets in targets.items():
        node_id, name = target
        key = f"{node_id}.{name}"
        value = graph[node_id]["inputs"][name]
        preset = _shared_range(presets)
        scaler = scalers.get(target)
        scale_step = _source_scale_step(graph, scaler, targets) if scaler is not None and preset is None else None
        try:
            parameter = _parameter(key, name, value, overrides.get(target) or {}, preset, scale_step)
        except ValueError:
            # A nonstandard literal outside the automatic range remains a fixed input.
            if target in overrides:
                raise
            continue
        parameters.append(parameter)
        bindings.setdefault(node_id, {})[name] = key
    if SEED_KEY in placeholders:
        parameters.append(SEED_PARAMETER)
    if len({parameter.key for parameter in parameters}) != len(parameters):
        raise ValueError("ambiguous workflow parameter names")
    # A hidden or shared input can still determine the batch without having its own stepper.
    batch_keys: set[str] = set()
    fixed_batch_size = 1
    for node_id, name in batch_targets:
        key = bindings.get(node_id, {}).get(name)
        if key is not None:
            batch_keys.add(key)
        elif type(value := graph[node_id]["inputs"][name]) is int:
            fixed_batch_size = max(fixed_batch_size, value)
    return Workflow(graph, bindings, tuple(parameters), frozenset(batch_keys), fixed_batch_size)


def _finite_float(token: str) -> float:
    number = float(token)
    if not math.isfinite(number):
        raise ValueError("non-finite workflow number")
    return number


@dataclass(frozen=True, slots=True)
class Workflow:
    """A trusted API graph. User input can only change designated input values."""

    graph: Graph
    bindings: Bindings
    parameters: tuple[WorkflowParameter, ...]
    _batch_keys: frozenset[str]
    _fixed_batch_size: int

    @staticmethod
    def load(path: Path) -> Workflow:
        try:
            validate_model_id(path.stem)
            graph = json_object(
                json.loads(
                    path.read_bytes(),
                    object_pairs_hook=unique_object,
                    parse_float=_finite_float,
                    parse_constant=_finite_float,
                )
            )
            for node_id, raw in graph.items():
                node = json_object(raw)
                node_class = node.get("class_type")
                if not node_id.strip() or not isinstance(node_class, str) or not node_class.strip():
                    raise ValueError("missing node class")
                _ = json_object(node.get("inputs"))
            validated = cast(Graph, graph)
            return _compile_workflow(validated)
        except (OSError, ValueError, TypeError, BackendError, RecursionError) as exc:
            raise BackendError(
                BackendErrorCategory.INCOMPATIBLE,
                f"Invalid workflow {path.name}. Use ComfyUI API JSON with {{{{prompt}}}} and valid controls.",
            ) from exc

    def resolve(self, inputs: ImageInputs, *, has_source: bool) -> tuple[ImageSetting, ...]:
        """Validate all controls and choose the seed before a job can enter the queue."""
        supplied = dict(inputs)
        if len(supplied) != len(inputs):
            raise ValueError("duplicate workflow input")
        if SOURCE_PARAMETER in self.parameters:
            if not has_source:
                raise ValueError("Choose a source image for this workflow.")
        elif has_source:
            raise ValueError("This workflow does not accept a source image.")
        settings = tuple(
            ImageSetting(parameter.key, parameter.label, parameter.resolve(supplied.pop(parameter.key, None)))
            for parameter in self.parameters
            if parameter.key != SOURCE_KEY
        )
        if SEED_KEY in supplied:
            raise ValueError("This workflow does not support a random seed.")
        if supplied:
            raise ValueError("The workflow no longer accepts these settings. Review the controls in Generate image.")
        return settings

    def batch_size(self, settings: tuple[ImageSetting, ...]) -> int:
        """Reserve the largest known batch without assuming independent branches multiply."""
        size = self._fixed_batch_size
        if not self._batch_keys:
            return size
        for key, _, value in settings:
            if key in self._batch_keys and type(value) is int:
                size = max(size, value)
        return size

    def bind_settings(self, prompt: str, settings: tuple[ImageSetting, ...], *, source_name: str | None) -> Graph:
        """Bind resolved values to this captured workflow once the source filename is known."""
        values = {item.key: item.value for item in settings}
        values[_PROMPT_KEY] = prompt
        if source_name is not None:
            values[SOURCE_KEY] = source_name
        bound = self.graph.copy()
        for node_id, names in self.bindings.items():
            node = self.graph[node_id].copy()
            node["inputs"] = node["inputs"].copy()
            for name, key in names.items():
                node["inputs"][name] = values[key]
            bound[node_id] = node
        return bound

    def prepare(
        self, prompt: str, inputs: ImageInputs = (), *, source_name: str | None = None
    ) -> tuple[Graph, tuple[ImageSetting, ...]]:
        """Resolve and bind a workflow with an already available source."""
        if source_name == "":
            raise ValueError("Choose a source image for this workflow.")
        settings = self.resolve(inputs, has_source=source_name is not None)
        return self.bind_settings(prompt, settings, source_name=source_name), settings

    def bind(self, prompt: str, inputs: ImageInputs = ()) -> Graph:
        return self.prepare(prompt, inputs)[0]
