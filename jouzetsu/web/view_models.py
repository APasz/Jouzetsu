"""Explicit chat read models; navigation belongs to each browser URL."""

from __future__ import annotations

from dataclasses import replace

from ..backend_models import GenerationProfile
from ..backend_protocol import BackendReachability, ModelAvailability
from ..inference_jobs import GenerationJob, GenerationMode, JobPhase
from ..runtime import RuntimePhase, RuntimeStatus
from ..state import AppState
from .icon import app_icon_url
from .views.chat import ChatSettingsView, ChatView, NavigationView
from .views.context import PageContext
from .views.images import workflow_key
from .views.model_controls import ModelChoice, model_choices, model_label


def _image_workflows(state: AppState) -> tuple[ModelChoice, ...]:
    """Offer only validated graphs. Cached configuration can include obsolete aliases."""
    choices: list[ModelChoice] = []
    for backend in state.config.backends.backends:
        if not backend.kind.generates_images or not backend.enabled:
            continue
        if state.inference.discovery_error(backend.id) is not None or (
            state.inference.health(backend.id).state is BackendReachability.OFFLINE
        ):
            continue
        discovery = state.inference.discovery(backend.id)
        if discovery is None:
            continue
        release_backend = backend if state.inference.supports_memory_release(backend.id) else None
        choices.extend(
            ModelChoice(
                workflow_key(backend.id, model.descriptor.key),
                f"{backend.name} / {model_label(model)}",
                workflow_parameters=discovery.workflow_parameters.get(model.descriptor.key, ()),
                memory_release_backend=release_backend,
            )
            for model in backend.models
            if model.descriptor.key in discovery.models_by_id
        )
    return tuple(choices)


def _image_status(state: AppState, job: GenerationJob) -> RuntimeStatus:
    status = job.status
    detail = job.model_name
    if job.cancelled:
        return status
    if job.phase is JobPhase.QUEUED and (position := state.inference.queue_position(job)):
        detail = f"Local #{position} · {detail}"
    phase = status.phase
    started_at = status.phase_started_at
    fraction = None
    if progress := job.image_progress:
        started_at = progress.stage_started_at
        if progress.stage == "pending":
            position_text = f" #{progress.position}" if progress.position else ""
            phase = RuntimePhase.QUEUED
            detail = f"ComfyUI{position_text} · {detail}"
        elif progress.stage == "uploading":
            detail = f"Uploading · {detail}"
        elif progress.stage == "downloading":
            detail = f"Downloading · {detail}"
        elif progress.steps:
            step, total = progress.steps
            fraction = step / total
            detail = f"Step {step}/{total} · {detail}"
    return replace(status, phase=phase, phase_started_at=started_at, progress=fraction, detail=detail)


def chat_view(state: AppState, chat_id: str, *, live: bool = False) -> ChatView:
    """Skip composer choices on the high-frequency streaming path."""
    session = state.session(chat_id)
    job = state.inference.job(chat_id)
    live_response = session.live_response
    if live_response is None and job is not None and not job.mode.is_title and job.replacement_id is None:
        live_response = job.preview
    status = session.runtime_status
    error = session.latest_error
    image_job = job if job is not None and job.mode is GenerationMode.IMAGE else None
    preview_url = None
    image_progress = None
    if error is not None and status.phase in (RuntimePhase.ERROR, RuntimePhase.OFFLINE):
        status = replace(status, detail=str(error).partition(". ")[0])
    elif image_job is not None and error is None:
        status = _image_status(state, image_job)
        image_progress = image_job.image_progress
        if image_progress and image_progress.preview:
            preview_url = f"/chats/{chat_id}/image-preview/{image_job.id}?v={image_job.preview_revision}"
    selected = session.chat.inference.selected_backend_id
    streaming = live and session.is_generating
    selected_model = None if streaming else session.chat.inference.selected_model
    profile = None if live else session.chat.inference.selected_profile
    backend = (
        None if streaming else next((item for item in state.config.backends.backends if item.id == selected), None)
    )
    model = (
        next((item for item in backend.models if item.descriptor.key == profile.model_id), None)
        if profile and backend and backend.kind.supports_reasoning_controls
        else None
    )
    if not session.is_generating and error is None:
        if selected is None or selected_model is None:
            status = replace(
                status,
                phase=RuntimePhase.NO_MODEL_SELECTED,
                detail="Select a backend" if selected is None else "Select a model",
            )
        else:
            if backend is None:
                status = replace(
                    status,
                    phase=RuntimePhase.ERROR,
                    detail="Selected backend was removed",
                )
            elif not backend.enabled or state.inference.health(selected).state is BackendReachability.OFFLINE:
                status = replace(
                    status,
                    phase=RuntimePhase.OFFLINE,
                    detail=backend.name + " unavailable",
                )
    return ChatView(
        chat=session.chat,
        image_workflows=() if live else _image_workflows(state),
        image_job_id=image_job.id if image_job and not image_job.preview.is_generated_image else None,
        image_batch_size=image_job.image_batch_size if image_job else 1,
        image_preview_url=preview_url,
        image_progress=image_progress,
        generating=session.is_generating,
        generating_title=job is not None and job.mode.is_title,
        runtime_status=status,
        generation_reasoning=session.live_reasoning,
        empty_state_message=session.empty_state_message,
        starter_prompts=() if live else tuple(state.config.ui.starter_prompts),
        message_action_style=state.config.ui.message_action_style,
        live_response=live_response,
        replacement_id=job.replacement_id if job else None,
        latest_error=error,
        save_failed=job is not None and job.phase is JobPhase.SAVE_FAILED,
        draft_write_error=state.persistence.chat_write_error is not None,
        unload_backend=backend
        if not live and backend and backend.enabled and backend.kind.supports_model_management
        else None,
        model_availability=state.inference.model_availability(selected_model)
        if backend is not None and selected_model is not None
        else ModelAvailability.UNKNOWN,
        reasoning_options=model.reasoning_options if model else (),
        reasoning_default=model.reasoning_default if model else None,
        reasoning_unavailable=bool(
            model
            and profile
            and (
                not model.resolve_reasoning(profile.reasoning)[1]
                or (profile.reasoning == "model_default" and model.reasoning_default_unavailable)
            )
        ),
    )


def chat_settings_view(state: AppState, chat_id: str) -> ChatSettingsView:
    chat = state.session(chat_id).chat
    job = state.inference.job(chat_id)
    backend_id = chat.inference.selected_backend_id
    backend = next(
        (backend for backend in state.config.backends.backends if backend.id == backend_id),
        None,
    )
    profile = chat.inference.selected_profile or GenerationProfile()
    support = backend.support_for_model(profile.model_id) if backend else None
    inactive = tuple(
        name for name in ("temperature", "top_p", "max_tokens") if support is None or getattr(support, name) is not True
    )
    return ChatSettingsView(
        chat=chat,
        generating=state.is_generating(chat_id),
        generating_title=job is not None and job.mode.is_title,
        model_choices=model_choices(backend, profile.model_id, availability=state.inference.model_availability),
        backends=state.config.backends,
        profile=profile,
        inactive_parameters=inactive,
    )


def navigation_view(state: AppState, context: PageContext, chat_id: str = "") -> NavigationView:
    device = state.config.access.devices.get(context.decision.device_id)
    chats = tuple(state.chats)
    return NavigationView(
        chats=chats,
        selected_chat_id=chat_id,
        generating_chat_ids=frozenset(chat.id for chat in chats if state.is_generating(chat.id)),
        app_icon_url=app_icon_url(state.config.ui.icon_colors),
        current_device_label=(device.label or context.client_label) if device else None,
    )
