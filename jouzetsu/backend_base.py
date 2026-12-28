"""Shared backend identity, health probing, and HTTP session ownership."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import UTC, datetime

from .backend_http import HttpTransport
from .backend_models import BackendId
from .backend_protocol import (
    BackendError,
    BackendErrorCategory,
    BackendHealth,
    BackendReachability,
    ModelDeletion,
    ModelDiscovery,
    ModelDownloads,
)
from .runtime import ModelDescriptor


class BackendBase[Transport: HttpTransport](ABC):
    def __init__(self, backend_id: BackendId, transport: Transport) -> None:
        self._id = backend_id
        self._transport = transport

    @property
    def id(self) -> BackendId:
        return self._id

    @property
    def model_downloads(self) -> ModelDownloads | None:
        return None

    @property
    def model_deletion(self) -> ModelDeletion | None:
        return None

    def unload_targets(self, model: ModelDescriptor) -> tuple[str, ...]:
        """Most backends unload only the model instances they report as loaded."""
        return model.loaded_instance_ids

    async def is_model_loaded(self, model_id: str) -> bool:
        return (await self.discover_models()).is_loaded(model_id)

    @abstractmethod
    async def discover_models(self) -> ModelDiscovery: ...

    async def probe(self) -> BackendHealth:
        try:
            _ = await self.discover_models()
        except BackendError as exc:
            if exc.category is not BackendErrorCategory.OFFLINE:
                raise
            return BackendHealth(BackendReachability.OFFLINE, datetime.now(UTC))
        return BackendHealth(BackendReachability.ONLINE, datetime.now(UTC))

    async def close(self) -> None:
        await self._transport.close()
