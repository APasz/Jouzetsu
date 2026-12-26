"""Discover and bind the editable inputs of a ComfyUI API workflow."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Final, NotRequired, TypedDict, cast

from .backend_http import json_object
from .backend_models import validate_model_id
from .backend_protocol import BackendError, BackendErrorCategory
from .image_generation import SEED_KEY, SEED_PARAMETER, ImageInputs, ImageSetting, ParameterValue, WorkflowParameter
from .image_storage import ImageLimits

_PROMPT: Final = "{{prompt}}"
_SEED: Final = "{{seed}}"
_PROMPT_KEY: Final = "prompt"


class Node(TypedDict):
    class_type: str
    inputs: dict[str, object]
    _meta: NotRequired[dict[str, object]]


type Graph = dict[str, Node]
type Bindings = dict[str, dict[str, str]]


@dataclass(frozen=True, slots=True)
class _Range:
    label: str
    minimum: int
    maximum: int
    step: int | None = None


_DIMENSIONS: Final = {"width": _Range("Width", 64, 4096, 8), "height": _Range("Height", 64, 4096, 8)}
_LATENT: Final = {**_DIMENSIONS, "batch_size": _Range("Batch size", 1, ImageLimits().max_images_per_message)}
_STEPS: Final = _Range("Steps", 1, 150)
_SAMPLING: Final = {"steps": _STEPS, "cfg": _Range("CFG", 0, 100), "denoise": _Range("Denoise", 0, 1)}
_COMMON: Final = {
    "EmptyLatentImage": _LATENT,
    "EmptySD3LatentImage": _LATENT,
    "EmptyFlux2LatentImage": _LATENT,
    "Flux2Scheduler": {**_DIMENSIONS, "steps": _STEPS},
    "KSampler": _SAMPLING,
    "KSamplerAdvanced": _SAMPLING,
    "BasicScheduler": {"steps": _STEPS, "denoise": _SAMPLING["denoise"]},
}
_ALLOWED_FIELDS: Final = frozenset({"label", "min", "max", "step", "choices"})


def _parameter(
    key: str, name: str, value: object, options: dict[str, object], preset: _Range | None
) -> WorkflowParameter:
    if options.keys() - _ALLOWED_FIELDS or type(value) not in (int, float, str, bool):
        raise ValueError("invalid workflow control or non-literal input")
    label = options.get("label", preset.label if preset else name.replace("_", " ").title())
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
    )


def _literal_target(graph: Graph, node_id: str, name: str) -> tuple[str, str] | None:
    """Follow shared primitive dimensions without replacing or breaking graph edges."""
    value = graph[node_id]["inputs"][name]
    if type(value) in (int, float):
        return node_id, name
    if isinstance(value, list):
        link = cast(list[object], value)
        if len(link) == 2 and isinstance(link[0], str) and type(link[1]) is int and link[1] == 0:
            source = graph.get(link[0])
            if (
                source
                and source["class_type"] in ("PrimitiveInt", "PrimitiveFloat")
                and type(source["inputs"].get("value")) in (int, float)
            ):
                return link[0], "value"
    return None


def _compile_controls(graph: Graph) -> tuple[Bindings, tuple[WorkflowParameter, ...]]:
    """Resolve shared inputs once and strip local control definitions from the API graph."""
    bindings: Bindings = {}
    targets: dict[tuple[str, str], _Range | None] = {}
    overrides: dict[tuple[str, str], dict[str, object] | None] = {}
    has_prompt = has_seed = False
    for node_id, node in graph.items():
        inputs = node["inputs"]
        for name, value in inputs.items():
            if value in (_PROMPT, _SEED):
                bindings.setdefault(node_id, {})[name] = _PROMPT_KEY if value == _PROMPT else SEED_KEY
                has_prompt |= value == _PROMPT
                has_seed |= value == _SEED
        for name, preset in _COMMON.get(node["class_type"], {}).items():
            if name in inputs and (target := _literal_target(graph, node_id, name)):
                targets[target] = preset
        metadata = json_object(node.get("_meta", {}))
        for name, options in json_object(metadata.pop("jouzetsu", {})).items():
            if name not in inputs or inputs[name] in (_PROMPT, _SEED):
                raise ValueError("custom controls require an existing literal input")
            target = _literal_target(graph, node_id, name) or (node_id, name)
            if target in overrides:
                raise ValueError("multiple control definitions for the same input")
            overrides[target] = None if options is False else json_object(options)
            targets.setdefault(target, None)
    if not has_prompt:
        raise ValueError("missing prompt binding")

    parameters: list[WorkflowParameter] = []
    for target, preset in targets.items():
        options = overrides.get(target, {})
        if options is None:
            continue
        node_id, name = target
        key = f"{node_id}.{name}"
        value = graph[node_id]["inputs"][name]
        try:
            parameter = _parameter(key, name, value, options, preset)
        except ValueError:
            # A nonstandard literal outside the automatic range remains a fixed input.
            if target in overrides:
                raise
            continue
        parameters.append(parameter)
        bindings.setdefault(node_id, {})[name] = key
    if has_seed:
        parameters.append(SEED_PARAMETER)
    if len({parameter.key for parameter in parameters}) != len(parameters):
        raise ValueError("ambiguous workflow parameter names")
    return bindings, tuple(parameters)


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate workflow key")
    return fields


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

    @classmethod
    def load(cls, path: Path) -> Workflow:
        try:
            validate_model_id(path.stem)
            graph = json_object(
                json.loads(
                    path.read_bytes(),
                    object_pairs_hook=_unique_object,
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
            return cls(validated, *_compile_controls(validated))
        except (OSError, ValueError, TypeError, BackendError, RecursionError) as exc:
            raise BackendError(
                BackendErrorCategory.INCOMPATIBLE,
                f"Invalid workflow {path.name}. Use ComfyUI API JSON with {_PROMPT} and valid controls.",
            ) from exc

    def prepare(self, prompt: str, inputs: ImageInputs = ()) -> tuple[Graph, tuple[ImageSetting, ...]]:
        """Validate the requested settings and capture the exact submitted values."""
        supplied = dict(inputs)
        if len(supplied) != len(inputs):
            raise ValueError("duplicate workflow input")
        settings = tuple(
            ImageSetting(parameter.key, parameter.label, parameter.resolve(supplied.pop(parameter.key, None)))
            for parameter in self.parameters
        )
        if SEED_KEY in supplied:
            raise ValueError("This workflow does not support a random seed.")
        if supplied:
            raise ValueError("The workflow no longer accepts these settings. Review the controls in Generate image.")
        values = {item.key: item.value for item in settings}
        values[_PROMPT_KEY] = prompt
        bound = self.graph.copy()
        for node_id, names in self.bindings.items():
            node = self.graph[node_id].copy()
            node["inputs"] = node["inputs"].copy()
            for name, key in names.items():
                node["inputs"][name] = values[key]
            bound[node_id] = node
        return bound, settings

    def bind(self, prompt: str, inputs: ImageInputs = ()) -> Graph:
        return self.prepare(prompt, inputs)[0]
