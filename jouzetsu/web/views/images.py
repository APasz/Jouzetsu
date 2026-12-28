"""Image previews shared by saved messages and the composer draft."""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Iterator
from typing import Final, Literal, NamedTuple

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
from .feedback import dialog_feedback, render_streaming_pending
from .icons import IconName, render_icon
from .model_controls import ModelChoice

_IMAGE_UPLOAD_FORM_ID: Final[str] = "composer-image-upload"
IMAGE_DIALOG_ID: Final[str] = "generate-image-dialog"
_GENERATION_FORM_ID: Final = "generate-image-form"
_IMAGE_WORKFLOW_SUFFIX: Final = " - Image to image"
_NO_SOURCE_LABEL: Final = "None (text to image)"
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


class _WorkflowChoice(NamedTuple):
    """One visible option and the optional source-driven variant on the same server."""

    primary: ModelChoice
    edit: ModelChoice | None

    @property
    def edit_key(self) -> str | None:
        return self.edit.key if self.edit else None

    @property
    def requires_source(self) -> bool:
        return SOURCE_PARAMETER in self.primary.workflow_parameters

    def includes(self, key: str) -> bool:
        return key == self.primary.key or key == self.edit_key


def _workflow_choices(workflows: tuple[ModelChoice, ...]) -> tuple[_WorkflowChoice, ...]:
    """Match filenames and input types, independently of aliases and discovery order."""
    edits = {item.key: item for item in workflows if SOURCE_PARAMETER in item.workflow_parameters}
    pairs = {
        item.key: edit
        for item in workflows
        if item.key not in edits and (edit := edits.get(item.key + _IMAGE_WORKFLOW_SUFFIX))
    }
    paired_edits = {edit.key for edit in pairs.values()}
    return tuple(_WorkflowChoice(item, pairs.get(item.key)) for item in workflows if item.key not in paired_edits)


def _parameter_field(
    parameter: WorkflowParameter, values: dict[str, str], *, text_key: str | None, image_key: str | None, editing: bool
) -> HTML:
    key = image_key if editing else text_key
    default = parameter.form_default
    value = values.get(key, default) if key else default
    attributes: dict[str, str | bool] = {
        "name": PARAMETER_PREFIX + (key or parameter.key),
        "data_parameter_default": default,
        "disabled": key is None,
    }
    if text_key != image_key:
        attributes["data_text_name"] = PARAMETER_PREFIX + text_key if text_key else ""
        attributes["data_image_name"] = PARAMETER_PREFIX + image_key if image_key else ""
    if parameter.key == NEGATIVE_KEY:
        return field(
            parameter.label,
            Textarea(_textarea_value(value), rows=2, placeholder="Optional", **attributes),
            classes="jouzetsu-negative-prompt",
        )
    if choices := parameter.options:
        unavailable = value not in choices
        control = Select(
            Option("Previous choice unavailable", value="", data_unavailable_choice=value, disabled=True, selected=True)
            if unavailable
            else None,
            *(Option(item, value=item, selected=item == value) for item in choices),
            required=unavailable,
            **attributes,
        )
    else:
        control = Input(
            type="number",
            value=value,
            min=parameter.minimum,
            max=parameter.maximum,
            step=parameter.step if parameter.step is not None else "any",
            required=parameter.default is not None,
            placeholder="Random" if parameter.default is None else None,
            data_dimension=parameter.dimension,
            **attributes,
        )
    return field(parameter.label, control)


def _dimension_actions(choice: _WorkflowChoice, selected: str) -> HTML | None:
    def supports_resize(item: ModelChoice) -> bool:
        axes = [parameter.dimension for parameter in item.workflow_parameters if parameter.dimension]
        return axes.count("height") == axes.count("width") == 1

    resizable = [item.key for item in choice if item is not None and supports_resize(item)]
    if not resizable:
        return None
    only = resizable[0] if choice.edit and len(resizable) == 1 else None
    return Div(
        Select(
            Option("Aspect ratio…", value=""),
            *(Option(f"{width}:{height}", value=f"{width}:{height}") for width, height in _ASPECT_RATIOS),
            aria_label="Apply aspect ratio",
            data_aspect_ratio="true",
        ),
        Button("Swap width and height", type="button", cls="jouzetsu-button", data_swap_dimensions="true"),
        cls="jouzetsu-dimension-actions",
        data_resize_workflow=only,
        hidden=only is not None and only != selected,
    )


def _source_picker(
    chat: Chat, selected: ImageAttachment | None, *, mode: Literal["hidden", "text", "edit", "required"]
) -> HTML:
    """Share a single list and thumbnail across all image-to-image workflows."""
    images = {image.id: image for image in chat.image_attachments()}
    paired = mode in ("text", "edit")
    enabled = mode != "hidden"
    # Older text drafts could retain a source while the picker was hidden.
    retained = selected if mode == "text" else None
    if retained:
        selected = None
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
                Option("Choose from this chat…", value="", label=_NO_SOURCE_LABEL if paired else None),
                *(
                    Option(
                        f"{image.name} · {image.width} × {image.height}",
                        value=image.id,
                        selected=selected is not None and selected.id == image.id,
                    )
                    for image in reversed(images.values())
                ),
                name="source_id",
                required=not paired,
                data_no_source_label=_NO_SOURCE_LABEL,
                data_retained_source=retained.id if retained else None,
            ),
        ),
        Button("Upload image", type="button", cls="jouzetsu-button", data_source_upload="true"),
        Button("Remove source", type="button", cls="jouzetsu-button", data_remove_source="true", hidden=not selected),
        Input(type="file", accept=_ACCEPT_IMAGES, hidden=True, data_source_file="true"),
        Small(
            "Choose, paste or drop a source for image-to-image.",
            cls="jouzetsu-form-help",
            data_source_hint="true",
            hidden=not paired or selected is not None,
        ),
        Small(
            "Generate sends the original image to ComfyUI and saves it with the result.",
            cls="jouzetsu-form-help",
            data_source_notice="true",
            hidden=paired and selected is None,
        ),
        cls="jouzetsu-workflow-fields jouzetsu-source-picker",
        data_source_picker="true",
        hidden=not enabled,
        disabled=not enabled,
    )


def _parameter_fields(choice: _WorkflowChoice, values: dict[str, str], *, editing: bool) -> Iterator[HTML]:
    """Render one input for each compatible pair. Keep ambiguous or mode-specific inputs independent."""
    parameters = choice.primary.workflow_parameters
    if choice.edit is None:
        for item in parameters:
            if item != SOURCE_PARAMETER:
                yield _parameter_field(item, values, text_key=item.key, image_key=item.key, editing=False)
        return

    remaining = {item.key: item for item in choice.edit.workflow_parameters if item != SOURCE_PARAMETER}
    counts = Counter(item.label for item in parameters)
    edit_counts = Counter(item.label for item in remaining.values())
    matches = {item.label: item for item in remaining.values() if counts[item.label] == edit_counts[item.label] == 1}
    for item in parameters:
        other = matches.get(item.label)
        if other is not None:
            del remaining[other.key]
            if item.shares_control_with(other):
                yield _parameter_field(item, values, text_key=item.key, image_key=other.key, editing=editing)
                continue
        yield _parameter_field(item, values, text_key=item.key, image_key=None, editing=editing)
        if other is not None:
            yield _parameter_field(other, values, text_key=None, image_key=other.key, editing=editing)
    for item in remaining.values():
        yield _parameter_field(item, values, text_key=None, image_key=item.key, editing=editing)


def _workflow_controls(
    chat: Chat,
    choices: tuple[_WorkflowChoice, ...],
    selected: str,
    inputs: ImageInputs,
    source: ImageAttachment | None,
    *,
    active: _WorkflowChoice | None,
) -> HTML:
    values = dict(inputs)
    # Refresh the form only for changed graph definitions or a newer draft, independently of live input values.
    schema = tuple((item.key, item.workflow_parameters) for choice in choices for item in choice if item is not None)
    groups = [
        Fieldset(
            *_parameter_fields(choice, values if choice is active else {}, editing=selected == choice.edit_key),
            _dimension_actions(choice, selected),
            data_requires_source="true" if choice.requires_source else None,
            cls="jouzetsu-form-grid jouzetsu-workflow-fields",
            data_workflow_fields=choice.primary.key,
            aria_label="Workflow settings",
            disabled=choice is not active,
            hidden=choice is not active,
        )
        for choice in choices
        if choice.primary.workflow_parameters or choice.edit
    ]
    if active is None and inputs:
        groups.append(
            Fieldset(
                *(Input(type="hidden", name=PARAMETER_PREFIX + key, value=value) for key, value in inputs),
                data_workflow_fields=selected,
            )
        )
    if active and active.edit:
        mode = "edit" if selected == active.edit_key else "text"
    else:
        mode = "required" if active and active.requires_source else "hidden"
    return Div(
        _source_picker(chat, source, mode=mode) if any(item.edit or item.requires_source for item in choices) else None,
        *groups,
        data_workflow_controls="true",
        data_workflow_schema=hashlib.sha256(repr(schema).encode()).hexdigest(),
        hidden=active is None or not (active.primary.workflow_parameters or active.edit),
    )


def _workflow_selector(choices: tuple[_WorkflowChoice, ...], selected: str, active: _WorkflowChoice | None) -> HTML:
    def option(choice: _WorkflowChoice) -> HTML:
        item = choice.primary
        return Option(
            item.label,
            value=selected if choice is active else item.key,
            selected=choice is active,
            data_text_workflow=item.key if choice.edit else None,
            data_image_workflow=choice.edit_key,
            data_memory_form=memory_release_form_id(item.memory_release_backend)
            if item.memory_release_backend
            else None,
        )

    return field(
        "Workflow",
        Select(
            Option(
                "Previous workflow unavailable. Choose another." if choices else "No workflows available.",
                value="",
                selected=True,
                disabled=True,
            )
            if active is None
            else None,
            *(option(choice) for choice in choices),
            name="workflow",
            data_unavailable_workflow=selected if active is None else None,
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
    choices = _workflow_choices(workflows)
    active = next((choice for choice in choices if choice.includes(selected)), None)
    return Dialog(
        Div(
            Form(
                Div(
                    H2("Generate image", cls="jouzetsu-modal-title", id="generate-image-title"),
                    close_dialog_button(IMAGE_DIALOG_ID),
                    cls="jouzetsu-dialog-heading",
                ),
                _workflow_selector(choices, selected, active),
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
                _workflow_controls(chat, choices, selected, inputs, source, active=active),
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


def render_message_gallery(
    images: tuple[ImageAttachment, ...], *, job_id: str | None = None, preview_url: str | None = None
) -> HTML:
    """Reserve a square tile for the live frame or show the saved attachment links."""
    return Div(
        Div(
            Img(
                src=preview_url,
                hidden=True,
                alt="Generation preview",
                id="generation-preview",
                data_image_preview=job_id,
            ),
            None if images else render_streaming_pending(),
            cls="jouzetsu-generation-tile",
        )
        if job_id is not None
        else None,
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
