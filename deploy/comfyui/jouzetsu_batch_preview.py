"""ComfyUI extension for a live batch grid on connections that request it."""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from math import ceil
from typing import Final, Protocol, Self

from PIL import Image


class _Latents(Protocol):
    """The subset of a ComfyUI tensor used for previewing a batch."""

    @property
    def ndim(self) -> int: ...
    def __len__(self) -> int: ...
    def __getitem__(self, index: slice) -> Self: ...


_FEATURE: Final = "jouzetsu_batch_preview"
_GAP: Final = 2
_flags = import_module("comfy_api.feature_flags")
_progress = import_module("comfy_execution.progress")
_server = import_module("server").PromptServer
_latent_preview = import_module("latent_preview")
_previewer = _latent_preview.Latent2RGBPreviewer
_LIMIT: Final[int] = _latent_preview.MAX_PREVIEW_RESOLUTION
_decode: Callable[[object, _Latents], Image.Image] = _previewer.decode_latent_to_preview


def _tile_limit(cells: int) -> int:
    return max(1, (_LIMIT + _GAP) // cells - _GAP)


def _preview(self: object, x0: _Latents) -> Image.Image:
    """Keep the native decoder and transport, changing only the preview pixels."""
    if x0.ndim != 4 or len(x0) < 2:
        return _decode(self, x0)
    client_id: str | None = _progress.get_progress_state().client_id
    if not client_id or not _flags.supports_feature(_server.instance.sockets_metadata, client_id, _FEATURE):
        return _decode(self, x0)

    count = len(x0)
    first = _decode(self, x0[:1])

    def layout_cost(columns: int) -> tuple[int, int]:
        """Minimise the longest edge, breaking ties by the fewest empty cells."""
        rows = ceil(count / columns)
        return max(columns * (first.width + _GAP), rows * (first.height + _GAP)), rows * columns

    columns = min(range(count, 0, -1), key=layout_cost)
    rows = ceil(count / columns)
    # Avoid allocating a full-resolution grid only for ComfyUI to immediately downscale it.
    bounds = _tile_limit(columns), _tile_limit(rows)
    first.thumbnail(bounds, Image.Resampling.BILINEAR)
    width, height = first.width + _GAP, first.height + _GAP
    grid = Image.new("RGB", (columns * width - _GAP, rows * height - _GAP))
    grid.paste(first)
    for index in range(1, count):
        row, column = divmod(index, columns)
        tile = _decode(self, x0[index : index + 1])
        if tile.size != first.size:
            tile.thumbnail(bounds, Image.Resampling.BILINEAR)
        grid.paste(tile, (column * width, row * height))
    return grid


# ComfyUI has no preview hook before its RGB decoder discards the rest of the batch.
_previewer.decode_latent_to_preview = _preview
_flags.set_server_feature(_FEATURE, True)
NODE_CLASS_MAPPINGS: dict[str, type] = {}
