"""Image previews shared by saved messages and the composer draft."""

from __future__ import annotations

from typing import Final, Literal

from ...backend_codec import backend_fingerprint
from ...backend_models import BackendId
from ...image_generation import NEGATIVE_KEY, SOURCE_PARAMETER, ImageInputs, WorkflowParameter
from ...models import Chat, ImageAttachment, ImageMediaType
from ..html import (
    H2,
    HTML,
    A,
    Button,
    Dialog,
    Div,
    Fieldset,
    Form,
    Img,
    Input,
    Noscript,
    Option,
    P,
    Select,
    Small,
    Span,
    Textarea,
)
from .backends import memory_release_form_id, render_memory_release
from .controls import close_dialog_button, field, post_button
from .feedback import dialog_feedback
from .icons import IconName, render_icon
from .model_controls import ModelChoice

_IMAGE_UPLOAD_FORM_ID: Final[str] = "composer-image-upload"
IMAGE_DIALOG_ID: Final[str] = "generate-image-dialog"
_GENERATION_FORM_ID: Final = "generate-image-form"
_VIEWER_ID: Final = "image-viewer"
PARAMETER_PREFIX: Final = "parameter."
_ASPECT_RATIOS: Final = ((1, 1), (4, 3), (3, 4), (3, 2), (2, 3), (16, 9), (9, 16), (21, 9))
_ACCEPT_IMAGES: Final = ",".join(media.value for media in ImageMediaType)


def workflow_key(backend_id: BackendId, model_id: str) -> str:
    """Distinguish workflows with the same filename on different servers."""
    return f"{backend_id}:{model_id}"


def _textarea_value(text: str) -> str:
    # HTML discards one initial newline in a textarea.
    return "\n" + text if text.startswith(("\n", "\r")) else text


def _parameter_field(parameter: WorkflowParameter, saved: str | None) -> HTML:
    name = PARAMETER_PREFIX + parameter.key
    default = parameter.form_default
    value = default if saved is None else saved
    if parameter.key == NEGATIVE_KEY:
        return field(
            parameter.label,
            Textarea(
                _textarea_value(value),
                name=name,
                rows=2,
                placeholder="Optional",
                data_parameter_default=default,
            ),
            classes="jouzetsu-negative-prompt",
        )
    if choices := parameter.options:
        unavailable = value not in choices
        control = Select(
            Option("Previous choice unavailable", value="", data_unavailable_choice=value, disabled=True, selected=True)
            if unavailable
            else None,
            *(Option(item, value=item, selected=item == value) for item in choices),
            name=name,
            required=unavailable,
            data_parameter_default=default,
        )
    else:
        control = Input(
            name=name,
            type="number",
            value=value,
            min=parameter.minimum,
            max=parameter.maximum,
            step=parameter.step if parameter.step is not None else "any",
            required=parameter.default is not None,
            placeholder="Random" if parameter.default is None else None,
            data_dimension=parameter.dimension,
            data_parameter_default=default,
        )
    return field(parameter.label, control)


def _dimension_actions(parameters: tuple[WorkflowParameter, ...]) -> HTML | None:
    axes = [item.dimension for item in parameters if item.dimension]
    if axes.count("height") != 1 or axes.count("width") != 1:
        return None
    return Div(
        Select(
            Option("Aspect ratio…", value=""),
            *(Option(f"{width}:{height}", value=f"{width}:{height}") for width, height in _ASPECT_RATIOS),
            aria_label="Apply aspect ratio",
            data_aspect_ratio="true",
        ),
        Button("Swap width and height", type="button", cls="jouzetsu-button", data_swap_dimensions="true"),
        cls="jouzetsu-dimension-actions",
    )


def _source_picker(chat: Chat, selected: ImageAttachment | None, *, enabled: bool) -> HTML:
    """Share a single list and thumbnail across all image-to-image workflows."""
    images = {image.id: image for image in chat.image_attachments()}
    return Fieldset(
        Img(
            alt="Source preview",
            src=f"/images/{selected.id}?thumbnail=1" if enabled and selected else None,
            hidden=not (enabled and selected),
            loading="lazy",
            width=72,
            height=72,
        ),
        field(
            SOURCE_PARAMETER.label,
            Select(
                Option("Choose from this chat…", value=""),
                *(
                    Option(
                        f"{image.name} · {image.width} × {image.height}",
                        value=image.id,
                        selected=selected is not None and selected.id == image.id,
                    )
                    for image in reversed(images.values())
                ),
                name="source_id",
                required=True,
            ),
        ),
        Button("Upload image", type="button", cls="jouzetsu-button", data_source_upload="true"),
        Button("Remove source", type="button", cls="jouzetsu-button", data_remove_source="true", hidden=not selected),
        Input(type="file", accept=_ACCEPT_IMAGES, hidden=True, data_source_file="true"),
        Small("Generate sends the original image to ComfyUI and saves it with the result.", cls="jouzetsu-form-help"),
        cls="jouzetsu-workflow-fields jouzetsu-source-picker",
        data_source_picker="true",
        hidden=not enabled,
        disabled=not enabled,
    )


def _workflow_controls(
    chat: Chat,
    workflows: tuple[ModelChoice, ...],
    selected: str,
    inputs: ImageInputs,
    source: ImageAttachment | None,
    *,
    unavailable: bool,
) -> HTML:
    values = dict(inputs)
    source_workflows = {item.key for item in workflows if SOURCE_PARAMETER in item.workflow_parameters}
    groups = [
        Fieldset(
            *(
                _parameter_field(parameter, values.get(parameter.key) if item.key == selected else None)
                for parameter in item.workflow_parameters
                if parameter != SOURCE_PARAMETER
            ),
            _dimension_actions(item.workflow_parameters),
            data_requires_source="true" if item.key in source_workflows else None,
            cls="jouzetsu-form-grid jouzetsu-workflow-fields",
            data_workflow_fields=item.key,
            aria_label="Workflow settings",
            disabled=item.key != selected,
            hidden=item.key != selected,
        )
        for item in workflows
        if item.workflow_parameters
    ]
    if unavailable and inputs:
        groups.append(
            Fieldset(
                *(Input(type="hidden", name=PARAMETER_PREFIX + key, value=value) for key, value in inputs),
                data_workflow_fields=selected,
            )
        )
    return Div(
        _source_picker(chat, source, enabled=selected in source_workflows) if source_workflows else None,
        *groups,
        data_workflow_controls="true",
        hidden=not any(item.key == selected and item.workflow_parameters for item in workflows),
    )


def _workflow_selector(workflows: tuple[ModelChoice, ...], selected: str, *, unavailable: bool) -> HTML:
    return field(
        "Workflow",
        Select(
            Option(
                "Previous workflow unavailable. Choose another." if workflows else "No workflows available.",
                value="",
                selected=True,
                disabled=True,
            )
            if unavailable
            else None,
            *(
                Option(
                    item.label,
                    value=item.key,
                    selected=item.key == selected,
                    data_memory_form=memory_release_form_id(item.memory_release_backend)
                    if item.memory_release_backend
                    else None,
                )
                for item in workflows
            ),
            name="workflow",
            data_unavailable_workflow=selected if unavailable else None,
            required=True,
        ),
    )


def _memory_actions(workflows: tuple[ModelChoice, ...]) -> HTML:
    """Keep one independent release form per server, shared by all its workflows."""
    backends = {backend.id: backend for item in workflows if (backend := item.memory_release_backend)}
    return Div(
        *(
            Div(
                dialog_feedback(always_render=True),
                render_memory_release(backend, fingerprint=backend_fingerprint(backend)),
                data_memory_form=memory_release_form_id(backend),
                data_feedback_group="true",
                hidden=True,
            )
            for backend in backends.values()
        ),
        data_memory_actions="true",
    )


def render_generation_dialog(chat: Chat, workflows: tuple[ModelChoice, ...], *, generating: bool) -> HTML:
    """Use the latest saved edit, including an intentionally cleared prompt."""
    draft = chat.image_draft
    prompt = ""
    inputs: ImageInputs = ()
    source = chat.image_draft_source
    if draft is not None:
        selected = workflow_key(draft.workflow.backend_id, draft.workflow.model_id)
        prompt = draft.prompt
        inputs = draft.parameters
    elif previous := next((message for message in reversed(chat.messages) if message.is_generated_image), None):
        model = previous.attributions[0].model
        selected = workflow_key(model.backend_id, model.model_id)
        prompt = previous.content
        if previous.image_generation:
            inputs = previous.image_generation.variation_inputs
            source = previous.image_generation.source
    else:
        selected = next(
            (item.key for item in workflows if SOURCE_PARAMETER not in item.workflow_parameters), workflows[0].key
        )
    unavailable = all(workflow.key != selected for workflow in workflows)
    return Dialog(
        Div(
            Form(
                Div(
                    H2("Generate image", cls="jouzetsu-modal-title", id="generate-image-title"),
                    close_dialog_button(IMAGE_DIALOG_ID),
                    cls="jouzetsu-dialog-heading",
                ),
                _workflow_selector(workflows, selected, unavailable=unavailable),
                field(
                    "Image prompt",
                    Textarea(
                        _textarea_value(prompt),
                        name="prompt",
                        rows=5,
                        required=True,
                        autofocus=True,
                        placeholder="Describe the image you want…",
                    ),
                ),
                _workflow_controls(chat, workflows, selected, inputs, source, unavailable=unavailable),
                P(
                    "Jouzetsu saves this draft in the chat. Generate sends your prompt and settings to ComfyUI.",
                    cls="jouzetsu-form-help",
                ),
                id=_GENERATION_FORM_ID,
                action="/chat/generate-image",
                method="post",
                data_chat_mutation="true",
            ),
            dialog_feedback(always_render=True),
            Div(
                _memory_actions(workflows),
                Button(
                    "Reset settings",
                    type="button",
                    cls="jouzetsu-button jouzetsu-button-muted",
                    data_reset_workflow="true",
                ),
                Button(
                    "Generate",
                    type="submit",
                    form=_GENERATION_FORM_ID,
                    cls="jouzetsu-button jouzetsu-button-primary",
                    disabled=generating or not workflows,
                    data_generate_image="true",
                ),
                cls="jouzetsu-dialog-actions",
            ),
            cls="jouzetsu-modal-card jouzetsu-dialog-body",
        ),
        id=IMAGE_DIALOG_ID,
        data_image_dialog="true",
        data_image_draft_revision=chat.image_draft_revision,
        cls="jouzetsu-dialog",
        aria_labelledby="generate-image-title",
    )


def render_image_viewer() -> HTML:
    """Share a single full-screen dialog across message galleries."""

    def control(icon: IconName, label: str, action: Literal["previous", "next", "in", "out", "close"]) -> HTML:
        return Button(
            render_icon(icon),
            type="button",
            cls="jouzetsu-icon-button",
            data_viewer_action=action if action != "close" else None,
            data_dialog_close=_VIEWER_ID if action == "close" else None,
            autofocus=action == "close",
            title=label,
            aria_label=label,
        )

    return Dialog(
        Div(
            Div(
                Div(
                    Span(data_viewer_position="true"),
                    Span(cls="jouzetsu-viewer-name"),
                    cls="jouzetsu-viewer-info",
                    role="status",
                ),
                A(
                    render_icon("download"),
                    download=True,
                    cls="jouzetsu-icon-button",
                    title="Download",
                    aria_label="Download",
                ),
                post_button(
                    render_icon("trash"),
                    action="",
                    marker="delete-viewer-image",
                    classes="jouzetsu-icon-button is-delete",
                    title="Delete image",
                    aria_label="Delete image",
                    confirm="Remove this image from the message? If no other references remain, its original and preview "
                    "will be permanently deleted from disk.",
                    chat_mutation=True,
                    disabled=True,
                ),
                control("close", "Close", "close"),
                cls="jouzetsu-viewer-bar",
            ),
            dialog_feedback(always_render=True),
        ),
        Div(
            Img(alt="", draggable="false"),
            Span(aria_live="polite", hidden=True),
            cls="jouzetsu-viewer-stage",
        ),
        Div(
            control("arrow-right", "Previous image", "previous"),
            control("minus", "Zoom out", "out"),
            Button("Fit", type="button", data_viewer_action="fit", aria_label="Fit to screen", title="Fit to screen"),
            control("plus", "Zoom in", "in"),
            control("arrow-right", "Next image", "next"),
            cls="jouzetsu-viewer-bar",
        ),
        id=_VIEWER_ID,
        cls="jouzetsu-image-viewer",
        data_keep_open_on_success="true",
        aria_label="Image viewer",
    )


def _image_link(image: ImageAttachment, *, in_message: bool) -> HTML:
    """Keep the original accessible without JavaScript and on modified clicks."""
    url = f"/images/{image.id}"
    return A(
        Img(src=f"{url}?thumbnail=1", alt=image.name, width=image.width, height=image.height, loading="lazy"),
        href=url,
        target="_blank",
        rel="noopener",
        title=f"{image.name} · {image.width:,} × {image.height:,}",
        cls="jouzetsu-image-preview",
        data_image_id=image.id,
        aria_haspopup="dialog" if in_message else None,
        aria_controls=_VIEWER_ID if in_message else None,
    )


def render_message_gallery(images: tuple[ImageAttachment, ...]) -> HTML:
    """Render one square tile per attachment in message order."""
    return Div(
        *(_image_link(image, in_message=True) for image in images),
        cls="jouzetsu-image-grid",
        data_testid="image-gallery",
    )


def render_composer_gallery(images: tuple[ImageAttachment, ...], *, chat_id: str = "") -> HTML:
    """Allow removal only for draft attachments, never while editing a caption."""
    return Div(
        *(
            Div(
                _image_link(image, in_message=False),
                Small(image.name, cls="jouzetsu-image-name"),
                Button(
                    "Remove",
                    type="submit",
                    formaction=f"/chats/{chat_id}/images/{image.id}/remove",
                    cls="jouzetsu-button jouzetsu-image-remove",
                    aria_label=f"Remove {image.name}",
                    data_testid="remove-draft-image",
                )
                if chat_id
                else None,
                cls="jouzetsu-composer-image",
            )
            for image in images
        ),
        cls="jouzetsu-image-gallery",
        data_testid="image-gallery",
    )


def render_image_upload(chat: Chat) -> HTML:
    """Keep uploaded draft attachments on the server before sending a message."""

    return Form(
        render_composer_gallery(chat.draft_images, chat_id=chat.id),
        Small(
            "Saving images…",
            hidden=True,
            role="status",
            cls="jouzetsu-form-help",
            data_image_upload_pending="true",
        ),
        Noscript(Button("Attach selected images", type="submit", cls="jouzetsu-button")),
        action=f"/chats/{chat.id}/images",
        id=_IMAGE_UPLOAD_FORM_ID,
        method="post",
        enctype="multipart/form-data",
        cls="jouzetsu-image-upload-form",
        data_image_upload_form="true",
        data_chat_id=chat.id,
    )


def render_image_upload_control() -> HTML:
    """Open the separate multipart upload form's picker from the composer menu."""

    return Div(
        Button(
            render_icon("image"),
            "Add images",
            type="button",
            title="Add images (or paste/drop)",
            cls="jouzetsu-button jouzetsu-composer-menu-item",
            data_image_picker="true",
            data_testid="add-images-button",
        ),
        Input(
            type="file",
            name="images",
            multiple=True,
            accept=_ACCEPT_IMAGES,
            form=_IMAGE_UPLOAD_FORM_ID,
            aria_label="Add images",
            hidden=True,
            data_testid="image-upload-input",
        ),
        data_image_upload_control="true",
    )
