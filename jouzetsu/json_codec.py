"""Strict JSON boundary validation shared by persisted document codecs."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Final, Literal, cast

_SURROGATES: Final[re.Pattern[str]] = re.compile(r"[\ud800-\udfff]")


def unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Reject duplicate JSON keys before a later value can overwrite an earlier one."""
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate JSON key")
    return fields


def is_utf8_text(value: str) -> bool:
    """JSON escapes can decode to unpaired surrogates that cannot be saved or rendered."""
    return value.isascii() or _SURROGATES.search(value) is None


def validate_document_id(document_id: str, *, document_name: Literal["chat", "character"]) -> None:
    """Require an identity that can name one persisted document inside its directory."""

    if not isinstance(cast(object, document_id), str):
        raise TypeError(f"{document_name} id must be text")
    if not document_id or not document_id.isalnum():
        raise ValueError(f"{document_name} id must be alphanumeric")


@dataclass(frozen=True, slots=True)
class JsonIssue:
    """One invalid JSON location and its explanation."""

    path: str
    message: str


class JsonValidationError(ValueError):
    """Raised when a persisted document cannot be decoded safely."""

    def __init__(self, issues: list[JsonIssue]) -> None:
        self.issues: tuple[JsonIssue, ...] = tuple(issues)
        super().__init__("; ".join(f"{issue.path}: {issue.message}" for issue in self.issues))


class FutureSchemaVersionError(ValueError):
    """A persisted document requires a newer application version to load safely."""

    def __init__(self, *, document_name: str, version: int, supported_version: int) -> None:
        self.document_name = document_name
        self.version = version
        self.supported_version = supported_version
        super().__init__(
            f"{document_name} schema version {version} is newer than supported version {supported_version}"
        )


class JsonDecoder:
    """Collect strict type and shape errors while decoding one JSON document."""

    def __init__(self) -> None:
        self.issues: list[JsonIssue] = []

    def issue(self, path: str, message: str) -> None:
        self.issues.append(JsonIssue(path, message))

    def raise_if_invalid(self) -> None:
        """Stop before interpreting a document whose shape or values are invalid."""

        if self.issues:
            raise JsonValidationError(self.issues)

    def object(
        self,
        raw: object,
        *,
        path: str,
        required: frozenset[str],
        optional: frozenset[str] = frozenset(),
    ) -> dict[str, object]:
        string_values: dict[str, object] = self.mapping(raw, path=path)
        keys = string_values.keys()
        if keys == required:
            return string_values
        accepted: frozenset[str] = required | optional
        for key in sorted(keys - accepted):
            self.issue(f"{path}.{key}", "is not a recognised setting")
        for key in sorted(required - keys):
            self.issue(f"{path}.{key}", "is required")
        return string_values

    def mapping(self, raw: object, *, path: str) -> dict[str, object]:
        """Decode a string-keyed object whose keys are application data."""

        if not isinstance(raw, dict):
            self.issue(path, "must be an object")
            return {}
        values: dict[object, object] = cast(dict[object, object], raw)
        if all(isinstance(key, str) for key in values):
            return cast(dict[str, object], values.copy())
        self.issue(path, "must use string keys")
        return {key: value for key, value in values.items() if isinstance(key, str)}

    def document_version(self, values: Mapping[str, object], *, path: str, supported: int) -> int | None:
        """Read a legacy/current version, isolating future documents before interpreting their fields."""

        if "schema_version" not in values:
            self.raise_if_invalid()
            return None
        version = self.integer(values["schema_version"], path=f"{path}.schema_version", default=supported)
        if version > supported:
            raise FutureSchemaVersionError(document_name=path, version=version, supported_version=supported)
        if version < 1:
            self.issue(f"{path}.schema_version", "must be a positive supported version")
        self.raise_if_invalid()
        return version

    def string(self, raw: object, *, path: str, default: str) -> str:
        if isinstance(raw, str):
            if is_utf8_text(raw):
                return raw
            self.issue(path, "must be valid UTF-8 text")
        else:
            self.issue(path, "must be a string")
        return default

    def boolean(self, raw: object, *, path: str, default: bool) -> bool:
        if isinstance(raw, bool):
            return raw
        self.issue(path, "must be a boolean")
        return default

    def optional_boolean(self, raw: object, *, path: str) -> bool | None:
        return None if raw is None else self.boolean(raw, path=path, default=False)

    def optional_string(self, raw: object, *, path: str) -> str | None:
        return None if raw is None else self.string(raw, path=path, default="")

    def choice[T](self, raw: object, *, path: str, choices: tuple[T, ...]) -> T:
        if isinstance(raw, str):
            for choice in choices:
                if raw == choice:
                    return choice
        self.issue(path, f"must be one of {', '.join(str(choice) for choice in choices)}")
        return choices[0]

    def construct[T](self, factory: Callable[[], T], *, path: str) -> T:
        """Reject boundary errors before invoking a domain model's validation."""

        self.raise_if_invalid()
        try:
            return factory()
        except (TypeError, ValueError) as exc:
            self.issue(path, str(exc))
            raise JsonValidationError(self.issues) from exc

    def integer(self, raw: object, *, path: str, default: int) -> int:
        if isinstance(raw, int) and not isinstance(raw, bool):
            return raw
        self.issue(path, "must be an integer")
        return default

    def optional_integer(self, raw: object, *, path: str, default: int | None) -> int | None:
        if raw is None:
            return None
        return self.integer(raw, path=path, default=default if default is not None else 1)

    def number(self, raw: object, *, path: str, default: float) -> float:
        if isinstance(raw, int | float) and not isinstance(raw, bool):
            try:
                value: float = float(raw)
            except OverflowError:
                pass
            else:
                if math.isfinite(value):
                    return value
        self.issue(path, "must be a finite number")
        return default

    def timestamp(self, raw: object, *, path: str) -> float:
        value = self.number(raw, path=path, default=0.0)
        if value < 0:
            self.issue(path, "must be a non-negative finite number")
        return value

    def list(self, raw: object, *, path: str) -> list[object]:
        if isinstance(raw, list):
            return cast(list[object], raw)
        self.issue(path, "must be a list")
        return []
