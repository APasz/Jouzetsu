"""Shared, strict streaming Chat Completions transport.

Only this module interprets the wire stream. Prompts, scheduling, persistence,
and model loading belong to the application and optional native adapter.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator
from contextlib import aclosing
from dataclasses import replace
from typing import cast

import aiohttp

from .async_workers import run_in_worker
from .backend_http import (
    CONNECT_TIMEOUT,
    STREAM_IDLE_TIMEOUT,
    HttpTransport,
    encode_payload,
    iter_sse_data,
    json_object,
    protocol_error,
    token_count,
)
from .backend_protocol import (
    BackendError,
    BackendErrorCategory,
    GenerationRequest,
)
from .image_storage import ImageStorage
from .runtime import (
    REASONING_OPTIONS,
    ChatStreamEvent,
    FirstToken,
    GenerationMetrics,
    ModelReady,
    PredictionComplete,
    PredictionFragment,
    ReasoningOption,
)
from .wire_messages import build_messages, reasoning_effort


async def completion_events(
    response: aiohttp.ClientResponse,
    *,
    ready: ModelReady,
    started_at: float,
    wire_model: str,
    native: bool = False,
) -> AsyncGenerator[ChatStreamEvent]:
    first_token_at: float | None = None
    output_tokens: int | None = None
    prompt_tokens: int | None = None
    stop_reason: str | None = None
    completed = False
    ready_emitted = False
    reported_model: str | None = None
    reported_reasoning: ReasoningOption | None = None
    async for data in iter_sse_data(response.content.iter_chunked(4096)):
        if data == "[DONE]":
            completed = True
            break
        try:
            chunk = json_object(cast(object, json.loads(data)))
        except (ValueError, TypeError) as exc:
            raise protocol_error() from exc
        if "error" in chunk:
            raise protocol_error("The backend reported a streaming error.")
        model = chunk.get("model")
        level = chunk.get("reasoning_effort")
        if level is not None:
            if level == "none":
                reported_reasoning = "off"
            elif level in REASONING_OPTIONS:
                reported_reasoning = level
        if model is not None:
            if not isinstance(model, str) or not model.strip() or model != model.strip():
                raise protocol_error()
            if reported_model is not None and reported_model != model:
                raise protocol_error("The backend changed model identity during a response.")
            if native and model not in {wire_model, ready.model_key}:
                raise protocol_error("The backend responded with an unexpected model instance.")
            reported_model = model
        if not ready_emitted:
            if not native and reported_model is not None:
                ready = replace(ready, model_key=reported_model, model_name=reported_model)
            yield ready
            ready_emitted = True
        elif not native and reported_model is not None and reported_model != ready.model_key:
            raise protocol_error("The backend reported model identity after starting its response.")
        raw_usage = chunk.get("usage")
        if raw_usage is not None:
            usage = json_object(raw_usage)
            output_tokens = token_count(usage, "completion_tokens")
            prompt_tokens = token_count(usage, "prompt_tokens")
        raw_choices = chunk.get("choices")
        if not isinstance(raw_choices, list):
            raise protocol_error()
        choices = cast(list[object], raw_choices)
        if len(choices) > 1:
            raise protocol_error()
        for raw_choice in choices:
            if stop_reason is not None:
                raise protocol_error("The backend returned a choice after it had finished.")
            choice = json_object(raw_choice)
            index = choice.get("index", 0)
            if type(index) is not int or index != 0:
                raise protocol_error("Multiple completion choices are unsupported.")
            finish = choice.get("finish_reason")
            if finish is not None:
                if not isinstance(finish, str) or not finish.strip():
                    raise protocol_error()
                if finish in {"tool_calls", "function_call"}:
                    raise BackendError(
                        BackendErrorCategory.INCOMPATIBLE,
                        "The backend requested unsupported tool execution.",
                    )
                stop_reason = finish
            delta = json_object(choice.get("delta"))
            if delta.get("role") is not None and delta.get("role") != "assistant":
                raise protocol_error("The backend returned an invalid completion role.")
            if any(delta.get(key) is not None for key in ("tool_calls", "function_call", "refusal")):
                raise BackendError(
                    BackendErrorCategory.INCOMPATIBLE,
                    "The backend returned unsupported non-text output.",
                )
            reasoning = delta.get("reasoning_content")
            if reasoning is None:
                reasoning = delta.get("reasoning")
            for content, is_reasoning in (
                (reasoning, True),
                (delta.get("content"), False),
            ):
                if content is None:
                    continue
                if not isinstance(content, str):
                    raise protocol_error()
                if content:
                    if first_token_at is None:
                        first_token_at = asyncio.get_running_loop().time()
                        yield FirstToken()
                    yield PredictionFragment(content, None, is_reasoning)
    if not completed and stop_reason is None:
        raise protocol_error("The backend disconnected before completing its response.")
    now = asyncio.get_running_loop().time()
    duration = now - first_token_at if first_token_at is not None else None
    yield PredictionComplete(
        GenerationMetrics(
            output_tokens=output_tokens,
            prompt_tokens=prompt_tokens,
            tokens_per_second=output_tokens / duration
            if output_tokens is not None and duration is not None and duration > 0
            else None,
            time_to_first_token_seconds=first_token_at - started_at if first_token_at is not None else None,
            stop_reason=stop_reason,
            reasoning_level=reported_reasoning,
        )
    )


def _encode_request(
    request: GenerationRequest,
    ready: ModelReady,
    images: ImageStorage | None,
    *,
    native: bool = False,
) -> bytes:
    """Prepare potentially large prompts and image payloads off the event loop."""
    payload: dict[str, object] = {
        "model": ready.instance_id or request.model.model_id,
        "messages": build_messages(request.messages, images),
        **request.wire_parameters,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if request.reasoning is not None and not native:
        raise BackendError(
            BackendErrorCategory.INCOMPATIBLE,
            "Reasoning controls are unavailable for this backend.",
        )
    if request.reasoning is not None:
        payload["reasoning_effort"] = reasoning_effort(request.reasoning)
    return encode_payload(payload)


class ChatCompletionsTransport(HttpTransport):
    """Chat Completions and Responses streaming over a shared HTTP session."""

    def __init__(self, base_url: str, images: ImageStorage | None = None, *, api_key_env: str | None = None) -> None:
        super().__init__(base_url, api_key_env=api_key_env)
        self.images = images

    async def stream(
        self,
        request: GenerationRequest,
        ready: ModelReady,
        *,
        native: bool = False,
        responses: bool = False,
    ) -> AsyncGenerator[ChatStreamEvent]:
        from .responses_transport import (
            encode_request as encode_responses,
            response_events,
        )

        if responses and not native:
            raise ValueError("Responses transport requires an LM Studio backend")
        try:
            payload = (
                await run_in_worker(encode_responses, request, ready, self.images)
                if responses
                else await run_in_worker(_encode_request, request, ready, self.images, native=native)
            )
            wire_model = ready.instance_id or request.model.model_id
            session = await self.session()
            started = asyncio.get_running_loop().time()
            async with session.post(
                f"{self.base_url}/{'responses' if responses else 'chat/completions'}",
                data=payload,
                headers={
                    "Accept": "text/event-stream",
                    "Content-Type": "application/json",
                },
                allow_redirects=False,
                timeout=aiohttp.ClientTimeout(
                    total=None,
                    sock_connect=CONNECT_TIMEOUT,
                    sock_read=STREAM_IDLE_TIMEOUT,
                ),
            ) as response:
                if response.status != 200:
                    raise BackendError(
                        BackendErrorCategory.INCOMPATIBLE
                        if response.status in {400, 404, 422}
                        else BackendErrorCategory.PROTOCOL,
                        f"The backend rejected generation (HTTP {response.status}).",
                    )
                if response.content_type != "text/event-stream":
                    raise protocol_error("The backend did not return a streaming response.")
                async with aclosing(
                    response_events(
                        response,
                        ready=ready,
                        started_at=started,
                        wire_model=wire_model,
                        requested_reasoning=request.reasoning,
                    )
                    if responses
                    else completion_events(
                        response,
                        ready=ready,
                        started_at=started,
                        wire_model=wire_model,
                        native=native,
                    )
                ) as events:
                    async for event in events:
                        yield event
        except TimeoutError as exc:
            raise BackendError(BackendErrorCategory.TIMEOUT, "The backend stopped responding.") from exc
        except aiohttp.ClientConnectionError as exc:
            raise BackendError(BackendErrorCategory.OFFLINE, "The backend connection was lost.") from exc
        except aiohttp.ClientError as exc:
            raise protocol_error() from exc
