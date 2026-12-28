"""Exercise the standalone ComfyUI extension without loading torch or a model."""

from __future__ import annotations

import runpy
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image


@dataclass(frozen=True)
class _Batch:
    colours: tuple[str, ...]
    ndim: int = 4

    def __len__(self) -> int:
        return len(self.colours)

    def __getitem__(self, index: slice) -> _Batch:
        return _Batch(self.colours[index], self.ndim)


def _load_preview(job: SimpleNamespace, size: tuple[int, int] = (10, 10)) -> Callable[[_Batch], Image.Image]:
    class Previewer:
        def decode_latent_to_preview(self, x0: _Batch) -> Image.Image:
            return Image.new("RGB", size, x0.colours[0])

    sockets = {"chat": {"jouzetsu_batch_preview"}, "other": set[str]()}
    server = SimpleNamespace(sockets_metadata=sockets)
    features: dict[str, bool] = {}

    def supports_feature(metadata: dict[str, set[str]], client: str, flag: str) -> bool:
        return flag in metadata[client]

    modules = {
        "latent_preview": SimpleNamespace(Latent2RGBPreviewer=Previewer, MAX_PREVIEW_RESOLUTION=512),
        "comfy_execution.progress": SimpleNamespace(get_progress_state=lambda: job),
        "comfy_api.feature_flags": SimpleNamespace(
            supports_feature=supports_feature, set_server_feature=features.__setitem__
        ),
        "server": SimpleNamespace(PromptServer=SimpleNamespace(instance=server)),
    }
    with patch.dict(sys.modules, modules):
        _ = runpy.run_path(str(Path(__file__).parents[1] / "deploy/comfyui/jouzetsu_batch_preview.py"))

    assert features == {"jouzetsu_batch_preview": True}
    return Previewer().decode_latent_to_preview


def test_batch_grid_uses_the_current_connection_and_preserves_sampler_order() -> None:
    job = SimpleNamespace(client_id="chat")
    preview = _load_preview(job)
    batch = _Batch(("red", "lime", "blue"))
    grid = preview(batch)
    assert grid.size == (22, 22)
    assert grid.getpixel((5, 5)) == (255, 0, 0)
    assert grid.getpixel((17, 5)) == (0, 255, 0)
    assert grid.getpixel((5, 17)) == (0, 0, 255)
    assert grid.getpixel((17, 17)) == (0, 0, 0)
    first = preview(batch[:1])
    assert first.size == (10, 10)
    assert preview(_Batch(batch.colours, ndim=5)) == first
    job.client_id = "other"
    assert preview(batch) == first
    job.client_id = None
    assert preview(batch) == first


def test_grid_avoids_unused_columns_for_portraits() -> None:
    preview = _load_preview(SimpleNamespace(client_id="chat"), (10, 26))
    assert preview(_Batch(("red",) * 5)).size == (34, 54)


def test_grid_fits_the_server_preview_limit_for_large_batches() -> None:
    preview = _load_preview(SimpleNamespace(client_id="chat"), (512, 512))
    grid = preview(_Batch(("red",) * 31 + ("blue",)))
    assert max(grid.size) <= 512
    assert grid.getpixel((0, 0)) == (255, 0, 0)
    assert grid.getpixel((100, 470)) == (0, 0, 255)
