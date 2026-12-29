"""Workflow controls, draft form values and the settings of a completed image batch."""

from __future__ import annotations

import math
import secrets
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import TYPE_CHECKING, Final, Literal, NamedTuple, cast

from .json_codec import is_utf8_text

if TYPE_CHECKING:
    from .models import ImageAttachment, ImageCrop

# ComfyUI's browser editor must be able to represent every generated seed exactly.
_SEED_BITS: Final = 53
_MAX_SEED: Final = 2**_SEED_BITS - 1
_BOOLEAN_OPTIONS: Final = ("True", "False")
SEED_KEY: Final = "seed"
NEGATIVE_KEY: Final = "negative_prompt"
SOURCE_KEY: Final = "image"
type Dimension = Literal["width", "height"]

type ImageInputs = tuple[tuple[str, str], ...]
type ParameterValue = int | float | str | bool


def validate_image_inputs(inputs: ImageInputs) -> None:
    """Keep incomplete form edits as text until the selected workflow validates them."""
    if not isinstance(cast(object, inputs), tuple):
        raise TypeError("image inputs must be an immutable sequence")
    if not inputs:
        return
    for pair in inputs:
        if not isinstance(cast(object, pair), tuple) or len(pair) != 2:
            raise TypeError("image inputs must be key and value pairs")
        if not all(isinstance(cast(object, item), str) for item in pair) or not pair[0].strip():
            raise ValueError("image inputs require named text fields")
    if len(dict(inputs)) != len(inputs):
        raise ValueError("duplicate workflow input")


class ImageSetting(NamedTuple):
    key: str
    label: str
    value: ParameterValue


@dataclass(frozen=True, slots=True)
class ImageGeneration:
    """Effective settings and elapsed server request time, independent of the live graph."""

    settings: tuple[ImageSetting, ...]
    duration_seconds: float
    source: ImageAttachment | None = None
    crop: ImageCrop | None = None

    def __post_init__(self) -> None:
        from .models import validate_image_source

        validate_image_source(self.source, self.crop)
        if not isinstance(cast(object, self.settings), tuple) or not all(
            isinstance(cast(object, item), ImageSetting) for item in self.settings
        ):
            raise TypeError("image settings must be an immutable tuple of ImageSetting values")
        if (
            type(self.duration_seconds) not in (int, float)
            or not math.isfinite(self.duration_seconds)
            or self.duration_seconds < 0
        ):
            raise ValueError("invalid image generation duration")
        if len({item.key for item in self.settings}) != len(self.settings):
            raise ValueError("duplicate image setting")
        for key, label, value in self.settings:
            if not key.strip() or not label.strip() or type(value) not in (int, float, str, bool):
                raise ValueError("invalid image setting")
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("non-finite image setting")
            if key == SEED_KEY and (type(value) is not int or not 0 <= value <= _MAX_SEED):
                raise ValueError("invalid image seed")
            if key == NEGATIVE_KEY and not isinstance(value, str):
                raise ValueError("invalid negative prompt")

    @property
    def variation_inputs(self) -> ImageInputs:
        """Preserve the original controls but let the workflow choose a fresh seed."""
        return tuple((item.key, str(item.value)) for item in self.settings if item.key != SEED_KEY)


def _integer_input(raw: str) -> int:
    """Accept whole numbers in HTML number notation without rounding fractional seeds or sizes."""
    try:
        return int(raw)
    except ValueError:
        value = Decimal(raw)
        # Require a finite browser number before expanding an exponent into a Python integer.
        if not math.isfinite(value) or value != value.to_integral_value():
            raise
        return int(value)


@dataclass(frozen=True, slots=True)
class WorkflowParameter:
    """One allowed input. The literal in the graph determines its wire type."""

    key: str
    label: str
    default: ParameterValue | None
    minimum: int | float | None = None
    maximum: int | float | None = None
    step: int | float | None = None
    choices: tuple[str, ...] = ()
    dimension: Dimension | None = None
    source_scale_step: int | None = None
    is_batch_size: bool = False

    def __post_init__(self) -> None:
        if not all(text.strip() and is_utf8_text(text) for text in (self.label, self.key)):
            raise ValueError("invalid parameter label or key")
        if (self.default is None) != (self.key == SEED_KEY):
            raise ValueError("only a random seed can have no default")
        if type(self.is_batch_size) is not bool:
            raise TypeError("batch size marker must be boolean")
        if self.dimension is not None and (self.is_batch_size or self.dimension not in ("width", "height")):
            raise ValueError("invalid image dimension")
        if (self.dimension is not None or self.is_batch_size) and not all(
            type(value) is int for value in (self.default, self.minimum, self.maximum, self.step)
        ):
            raise ValueError("image dimensions and batch sizes require an integer default, limits and increment")
        if self.source_scale_step is not None and (
            type(self.source_scale_step) is not int or self.source_scale_step < 1 or type(self.default) is not float
        ):
            raise ValueError("source scaling requires a positive pixel multiple and a decimal megapixel control")
        if not isinstance(cast(object, self.choices), tuple) or not all(
            isinstance(cast(object, item), str) and is_utf8_text(item) for item in self.choices
        ):
            raise TypeError("parameter choices must be an immutable tuple of UTF-8 strings")
        text_binding = self.key in (NEGATIVE_KEY, SOURCE_KEY)
        if text_binding and (not isinstance(self.default, str) or self.choices or not is_utf8_text(self.default)):
            raise ValueError("invalid workflow text binding")
        if isinstance(self.default, (str, bool)):
            if any(value is not None for value in (self.minimum, self.maximum, self.step)):
                raise ValueError("text and choice parameters cannot have numeric limits")
            if text_binding:
                if self.key == SOURCE_KEY and self.default:
                    raise ValueError("a workflow cannot supply a source image path")
                return
            if isinstance(self.default, str) and self.default not in self.choices:
                raise ValueError("choices must include the workflow default")
            if isinstance(self.default, bool) and self.choices:
                raise ValueError("boolean parameters cannot have choices")
            if len(set(self.choices)) != len(self.choices):
                raise ValueError("duplicate parameter choice")
        elif self.choices or (self.step is not None and self.step <= 0):
            raise ValueError("invalid numeric parameter constraints")
        if self.default is not None:
            _ = self.resolve(self.form_default)

    @property
    def form_default(self) -> str:
        return "" if self.default is None else str(self.default)

    @property
    def options(self) -> tuple[str, ...]:
        return _BOOLEAN_OPTIONS if isinstance(self.default, bool) else self.choices

    def shares_control_with(self, other: WorkflowParameter) -> bool:
        """Equivalent inputs can use different node IDs in two variants of a workflow."""
        return (
            self.label == other.label
            and type(self.default) is type(other.default)
            and self.default == other.default
            and self.minimum == other.minimum
            and self.maximum == other.maximum
            and self.step == other.step
            and self.choices == other.choices
            and self.dimension == other.dimension
            and self.source_scale_step == other.source_scale_step
            and self.is_batch_size == other.is_batch_size
        )

    def resolve(self, raw: str | None) -> ParameterValue:
        """Apply the same type, range and step constraints used by the form."""
        if raw is None or (self.key == SEED_KEY and raw == ""):
            return self.default if self.default is not None else secrets.randbits(_SEED_BITS)
        if self.key == NEGATIVE_KEY:
            if not is_utf8_text(raw):
                raise ValueError("invalid negative prompt")
            return raw
        if isinstance(self.default, (str, bool)):
            if raw not in self.options:
                raise ValueError(f"Invalid choice for {self.label}.")
            return raw == "True" if isinstance(self.default, bool) else raw
        try:
            number = float(raw) if isinstance(self.default, float) else _integer_input(raw)
        except (ValueError, InvalidOperation) as exc:
            raise ValueError(f"Enter a valid number for {self.label}.") from exc
        if (
            (isinstance(number, float) and not math.isfinite(number))
            or (self.minimum is not None and number < self.minimum)
            or (self.maximum is not None and number > self.maximum)
        ):
            raise ValueError(f"{self.label} is outside the permitted range.")
        if self.step is not None:
            base = self.minimum if self.minimum is not None else self.default or 0
            if type(number) is int and type(base) is int and type(self.step) is int:
                remainder = (number - base) % self.step
            else:
                remainder = (Fraction(str(number)) - Fraction(str(base))) % Fraction(str(self.step))
            if remainder:
                raise ValueError(f"Invalid increment for {self.label}.")
        return number


SEED_PARAMETER: Final = WorkflowParameter(SEED_KEY, "Seed", None, 0, _MAX_SEED, 1)
SOURCE_PARAMETER: Final = WorkflowParameter(SOURCE_KEY, "Source image", "")
