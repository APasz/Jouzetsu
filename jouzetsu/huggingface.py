"""Inspect public Hub metadata without downloading model weights locally."""

from __future__ import annotations

import re
from typing import cast

from .backend_http import HttpTransport, json_object, protocol_error
from .model_downloads import QUANTIZATION_PATTERN, GGUFVariant, HuggingFaceModel, huggingface_repository

_QUANTIZATION_IN_FILENAME = re.compile(rf"(?:^|[._-])({QUANTIZATION_PATTERN})(?=[._-]|$)", re.IGNORECASE)
_SPLIT_SUFFIX = re.compile(r"-(\d{5})-of-(\d{5})$", re.IGNORECASE)


def parse_huggingface_model(repository: str, payload: dict[str, object]) -> HuggingFaceModel:
    """Only offer unambiguous GGUF quants with all advertised shards present."""
    if payload.get("private") is not False or payload.get("gated") is not False:
        raise ValueError("Only public, ungated Hugging Face repositories are supported.")
    siblings = payload.get("siblings")
    if not isinstance(siblings, list):
        raise protocol_error("Hugging Face returned an invalid file list.")
    files_by_quant: dict[str, dict[str, int | None]] = {}
    for raw in cast(list[object], siblings):
        item = json_object(raw)
        filename = item.get("rfilename")
        if not isinstance(filename, str):
            raise protocol_error("Hugging Face returned an invalid filename.")
        if not filename.lower().endswith(".gguf") or "mmproj" in filename.lower():
            continue
        stem = filename.rsplit("/", 1)[-1][:-5]
        matches = list(_QUANTIZATION_IN_FILENAME.finditer(stem))
        if not matches:
            continue
        quantization = matches[-1].group(1).upper()
        size = item.get("size")
        if size is not None and (type(size) is not int or size <= 0):
            raise protocol_error("Hugging Face returned an invalid file size.")
        files = files_by_quant.setdefault(quantization, {})
        if filename in files:
            raise protocol_error("Hugging Face returned duplicate files.")
        files[filename] = size
    variants: list[GGUFVariant] = []
    for quantization, files in sorted(files_by_quant.items()):
        groups: set[str] = set()
        shards: set[int] = set()
        shard_totals: set[int] = set()
        for filename in files:
            stem = filename[:-5]
            split = _SPLIT_SUFFIX.search(stem)
            groups.add(stem[: split.start()] if split else stem)
            if split:
                shards.add(int(split.group(1)))
                shard_totals.add(int(split.group(2)))
        if len(groups) != 1:
            raise ValueError(f"This repository has multiple models for {quantization}. Use a single-model repository.")
        if shard_totals and (
            len(shard_totals) != 1
            or (total := next(iter(shard_totals))) != len(shards)
            or len(files) != total
            or min(shards) != 1
            or max(shards) != total
        ):
            raise ValueError(f"The {quantization} GGUF is missing shards or has inconsistent split filenames.")
        sizes = tuple(files.values())
        size_bytes = sum(size for size in sizes if size is not None) if all(s is not None for s in sizes) else None
        stem = next(iter(groups)).rsplit("/", 1)[-1]
        match = list(_QUANTIZATION_IN_FILENAME.finditer(stem))[-1]
        # Hub registry tags match filename endings, including modifiers such as -imat.
        tag = stem[match.start(1) :]
        variants.append(GGUFVariant(quantization, size_bytes, tag if tag != quantization else None))
    if not variants:
        raise ValueError("No GGUF models with recognised quantization names were found in this repository.")
    return HuggingFaceModel(repository, tuple(variants))


async def inspect_huggingface_model(source: str) -> HuggingFaceModel:
    repository = huggingface_repository(source)
    transport = HttpTransport("https://huggingface.co")
    try:
        payload = await transport.json_request("GET", f"{transport.base_url}/api/models/{repository}?blobs=true")
        assert payload is not None
        return parse_huggingface_model(repository, payload)
    finally:
        await transport.close()
