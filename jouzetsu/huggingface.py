"""Inspect public Hub metadata without downloading model weights locally."""

from __future__ import annotations

import re
from typing import Final, cast

from .backend_http import HttpTransport, json_object, protocol_error
from .backend_protocol import BackendError
from .model_downloads import QUANTIZATION_PATTERN, GGUFVariant, HuggingFaceModel, huggingface_repository

_QUANTIZATION_IN_FILENAME = re.compile(rf"(?:^|[._-])({QUANTIZATION_PATTERN})(?=[._-]|$)", re.IGNORECASE)
_SPLIT_SUFFIX = re.compile(r"-(\d{5})-of-(\d{5})$", re.IGNORECASE)
_COMPANION_GGUF = re.compile(r"(?:^|/)(?:ple|trunk\d+)(?=[._-]|$)", re.IGNORECASE)
_ADAPTER_GGUF = re.compile(r"(?:^|[./_-])(?:adapters?|lora)(?=[./_-]|$)", re.IGNORECASE)
_MERGED_GGUF = re.compile(r"(?:^|[./_-])merged(?=[./_-]|$)", re.IGNORECASE)
_RUNTIME_PACKAGES: Final[dict[str, str]] = {"strata": "Strata"}


def _is_companion_gguf(stem: str) -> bool:
    """Recognise component names while retaining explicitly merged adapters."""
    return bool(_COMPANION_GGUF.search(stem) or (_ADAPTER_GGUF.search(stem) and not _MERGED_GGUF.search(stem)))


def _validate_gguf_package(payload: dict[str, object]) -> None:
    """Reject known runtime-specific packages without an architecture allowlist."""
    raw = payload.get("gguf")
    if raw is None:
        return
    try:
        architecture = json_object(raw).get("architecture")
    except BackendError as exc:
        raise protocol_error("Hugging Face returned invalid GGUF metadata.") from exc
    if architecture is None:
        return
    if not isinstance(architecture, str) or not architecture.strip():
        raise protocol_error("Hugging Face returned an invalid GGUF architecture.")
    runtime_name = _RUNTIME_PACKAGES.get(architecture.strip().casefold().partition("-")[0])
    if runtime_name is not None:
        raise ValueError(
            f"This repository contains a {runtime_name} runtime package, which cannot run directly in Ollama or LM Studio. "
            "Choose a complete GGUF model for your backend."
        )


def parse_huggingface_model(repository: str, payload: dict[str, object]) -> HuggingFaceModel:
    """Offer complete GGUF file groups, excluding known packages and companion files."""
    if payload.get("private") is not False or payload.get("gated") is not False:
        raise ValueError("Only public, ungated Hugging Face repositories are supported.")
    _validate_gguf_package(payload)
    siblings = payload.get("siblings")
    if not isinstance(siblings, list):
        raise protocol_error("Hugging Face returned an invalid file list.")
    files_by_quant: dict[str, dict[str, int | None]] = {}
    companion_quants: set[str] = set()
    for raw in cast(list[object], siblings):
        item = json_object(raw)
        filename = item.get("rfilename")
        if not isinstance(filename, str):
            raise protocol_error("Hugging Face returned an invalid filename.")
        if not filename.lower().endswith(".gguf") or "mmproj" in filename.lower():
            continue
        stem = _SPLIT_SUFFIX.sub("", filename[:-5])
        matches = list(_QUANTIZATION_IN_FILENAME.finditer(stem.rsplit("/", 1)[-1]))
        if not matches:
            continue
        quantization = matches[-1].group(1).upper()
        if _is_companion_gguf(stem):
            # Native download APIs select by quantization, not by our filtered filename.
            companion_quants.add(quantization)
            continue
        size = item.get("size")
        if size is not None and (type(size) is not int or size <= 0):
            raise protocol_error("Hugging Face returned an invalid file size.")
        files = files_by_quant.setdefault(quantization, {})
        if filename in files:
            raise protocol_error("Hugging Face returned duplicate files.")
        files[filename] = size
    variants: list[GGUFVariant] = []
    for quantization, files in sorted(files_by_quant.items()):
        if quantization in companion_quants:
            continue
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
        if companion_quants:
            raise ValueError(
                "No unambiguous standalone GGUF downloads were found. Adapters, LoRAs, trunk files and PLE tables "
                "cannot be used alone. Choose a repository containing a complete model for your backend."
            )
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
