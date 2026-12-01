"""Helpers for changing one field in an otherwise valid JSON test document."""

from typing import cast

type JsonPath = tuple[str | int, ...]


def set_json_path(raw: dict[str, object], path: JsonPath, value: object) -> None:
    def lookup(node: object, key: str | int) -> object:
        return cast(list[object], node)[key] if isinstance(key, int) else cast(dict[str, object], node)[key]

    node: object = raw
    for key in path[:-1]:
        node = lookup(node, key)
    final = path[-1]
    if isinstance(final, int):
        cast(list[object], node)[final] = value
    else:
        cast(dict[str, object], node)[final] = value
