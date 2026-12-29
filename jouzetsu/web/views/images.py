"""Image previews shared by saved messages and the composer draft."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterator
from typing import Final, Literal, NamedTuple

from ...backend_codec import backend_fingerprint
from ...backend_models import BackendId
from ...chat_codec import encode_image_crop
from ...image_generation import NEGATIVE_KEY, SOURCE_PARAMETER, ImageInputs, WorkflowParameter
from ...models import Chat, ImageAttachment, ImageCrop, ImageMediaType
from ..html import (
    H2,
    HTML,
    A,
    Button,
    Details,
    Dialog,
    Div,
    Fieldset,
    Form,
    Img,
    Input,
    Label,
    Noscript,
    Option,
    Select,
    Small,
    Span,
    Summary,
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
        return Details(
            Summary(Span(parameter.label), Small(data_setting_summary="true", aria_hidden="true")),
            Textarea(
                _textarea_value(value), rows=2, placeholder="What to avoid…", aria_label=parameter.label, **attributes
            ),
            cls="jouzetsu-negative-prompt",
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
            data_source_scale_step=parameter.source_scale_step,
            inputmode="numeric" if parameter.dimension or parameter.is_batch_size else None,
            aria_label=parameter.label if parameter.is_batch_size else None,
            **attributes,
        )
    if parameter.is_batch_size:

        def stepper(icon: Literal["minus", "plus"], label: str) -> HTML:
            return Button(
                render_icon(icon),
                type="button",
                cls="jouzetsu-button",
                aria_label=f"{label} {parameter.label.lower()}",
                data_batch_step=icon,
            )

        return Div(
            Span(parameter.label, cls="jouzetsu-section-title"),
            Div(stepper("minus", "Decrease"), control, stepper("plus", "Increase")),
            cls="jouzetsu-batch-size",
        )
    return field(parameter.label, control)


type _ResolutionAction = Literal["undo", "reset", "swap", "apply", "cancel", "source-ratio", "source-size"]


def _resolution_controls() -> HTML:
    """Share one set of shortcuts. The active workflow supplies the actual numeric inputs."""

    def action(label: str, name: _ResolutionAction, *, description: str = "") -> HTML:
        return Button(
            label,
            type="button",
            cls="jouzetsu-button",
            data_resolution_action=name,
            aria_label=description or None,
            title=description or None,
        )

    return Div(
        Div(
            Span(Span(data_shape="true"), cls="jouzetsu-shape-preview", aria_hidden="true"),
            Div(
                Span("Resolution", cls="jouzetsu-section-title"),
                Small(data_resolution_summary="true", cls="jouzetsu-form-help"),
            ),
            action("Undo", "undo", description="Undo size change"),
            action("Reset", "reset", description="Reset resolution"),
            cls="jouzetsu-resolution-heading",
        ),
        Div(
            Button(
                render_icon("lock"),
                Span("Lock"),
                type="button",
                cls="jouzetsu-button",
                data_resolution_action="lock",
                aria_label="Lock aspect ratio",
                aria_pressed="false",
            ),
            action("Swap", "swap", description="Swap width and height"),
            cls="jouzetsu-resolution-fields",
        ),
        Div(data_quick_ratios="true", role="group", aria_label="Common aspect ratios"),
        Select(aria_label="Apply aspect ratio", title="Aspect ratio", data_aspect_ratio="true"),
        Select(aria_label="Resolution presets", data_size_preset="true"),
        Div(
            Input(
                type="text",
                aria_label="Custom aspect ratio",
                placeholder="e.g. 5:3",
                autocomplete="off",
                maxlength=24,
            ),
            action("Apply", "apply"),
            action("Cancel", "cancel"),
            data_custom_ratio="true",
            hidden=True,
        ),
        Div(
            action("Match source ratio", "source-ratio"),
            action("Match source size", "source-size"),
            data_match_source="true",
            hidden=True,
        ),
        Small(
            Span("Paste a size or ratio into either field.", data_resolution_hint="true"),
            Span(role="status", data_resolution_notice="true"),
            cls="jouzetsu-form-help jouzetsu-resolution-help",
        ),
        cls="jouzetsu-resolution",
        role="group",
        aria_label="Resolution",
        data_resolution="true",
        hidden=True,
    )


def _viewfinder(source: ImageAttachment | None, crop: ImageCrop | None) -> HTML:
    """Keep the original and the selected region separate, including in saved drafts."""
    return Div(
        Input(
            type="hidden",
            name="source_crop",
            disabled=crop is None,
            value=json.dumps(encode_image_crop(crop), separators=(",", ":")) if crop else "",
        ),
        Div(
            Div(
                Img(
                    alt="Source preview",
                    draggable="false",
                    loading="lazy",
                    src=f"/images/{source.id}?thumbnail=1" if source else None,
                ),
                Button(
                    Span(data_crop_frame="true"),
                    type="button",
                    aria_label="Move crop",
                    aria_describedby="crop-help",
                    data_crop_move="true",
                ),
                data_crop_stage="true",
            ),
            cls="jouzetsu-viewfinder-stage",
        ),
        Div(
            Small(data_crop_size="true"),
            Small(id="crop-help", cls="jouzetsu-form-help"),
            cls="jouzetsu-viewfinder-caption",
        ),
        Div(
            Label(
                Span("Zoom", cls="jouzetsu-field-label"),
                Input(type="range", min=1, max=4, step=0.01, value=1, data_crop_zoom="true"),
                Small("1×", aria_hidden="true", data_zoom_label="true"),
            ),
            Button(
                "Grid",
                type="button",
                cls="jouzetsu-button",
                data_crop_grid="true",
                aria_pressed="false",
                title="Show or hide thirds grid",
            ),
            Button(
                "Reset crop",
                type="button",
                cls="jouzetsu-button",
                data_crop_reset="true",
                aria_label="Reset crop",
                title="Restore the full image and its aspect ratio",
            ),
            cls="jouzetsu-viewfinder-tools",
        ),
        cls="jouzetsu-viewfinder",
        data_viewfinder="true",
        hidden=source is None,
    )


def _source_picker(
    chat: Chat,
    selected: ImageAttachment | None,
    crop: ImageCrop | None,
    *,
    mode: Literal["hidden", "text", "edit", "required"],
) -> HTML:
    """Share a single source and viewfinder across all image-to-image workflows."""
    # Resolve duplicate identifiers in the same order as Chat.image_source.
    images: dict[str, ImageAttachment] = {}
    for image in chat.image_attachments():
        images.setdefault(image.id, image)
    paired = mode in ("text", "edit")
    enabled = mode != "hidden"
    # Older text drafts could retain a source while the picker was hidden.
    retained = selected if mode == "text" else None
    if retained:
        selected = None
    return Fieldset(
        Div(
            field(
                SOURCE_PARAMETER.label,
                Select(
                    Option("Choose from this chat…", value="", label=_NO_SOURCE_LABEL if paired else None),
                    *(
                        Option(
                            f"{image.name} · {image.width} × {image.height}",
                            value=image.id,
                            data_width=image.width,
                            data_height=image.height,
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
            Button(
                "Upload", type="button", cls="jouzetsu-button", aria_label="Upload image", data_source_upload="true"
            ),
            Button(
                render_icon("close"),
                type="button",
                cls="jouzetsu-button",
                aria_label="Remove source",
                title="Remove source",
                data_remove_source="true",
                hidden=not selected,
            ),
            Input(type="file", accept=_ACCEPT_IMAGES, hidden=True, data_source_file="true"),
            cls="jouzetsu-source-controls",
        ),
        _viewfinder(selected if enabled else None, crop),
        Small(
            "Choose, paste or drop an image to edit it.",
            cls="jouzetsu-form-help",
            data_source_hint="true",
            hidden=selected is not None,
        ),
        cls="jouzetsu-workflow-fields jouzetsu-source-picker",
        data_source_picker="true",
        hidden=not enabled,
        disabled=not enabled,
    )


def _parameter_bindings(choice: _WorkflowChoice) -> Iterator[tuple[WorkflowParameter, str | None, str | None]]:
    """Share compatible inputs across variants, keeping ambiguous or mode-specific inputs independent."""
    parameters = choice.primary.workflow_parameters
    if choice.edit is None:
        for item in parameters:
            if item != SOURCE_PARAMETER:
                yield item, item.key, item.key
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
                yield item, item.key, other.key
                continue
        yield item, item.key, None
        if other is not None:
            yield other, None, other.key
    for item in remaining.values():
        yield item, None, item.key


def _workflow_controls(
    chat: Chat,
    choices: tuple[_WorkflowChoice, ...],
    selected: str,
    inputs: ImageInputs,
    source: ImageAttachment | None,
    crop: ImageCrop | None,
    *,
    active: _WorkflowChoice | None,
) -> HTML:
    values = dict(inputs)
    # Refresh the form only for changed graph definitions or a newer draft, independently of live input values.
    schema = tuple((item.key, item.workflow_parameters) for choice in choices for item in choice if item is not None)
    negatives: list[HTML] = []
    groups: list[HTML] = []
    for choice in choices:
        if not (choice.primary.workflow_parameters or choice.edit):
            continue
        settings: list[HTML] = []
        batches: list[HTML] = []
        attributes = {
            "data_workflow_fields": choice.primary.key,
            "disabled": choice is not active,
            "hidden": choice is not active,
        }
        for parameter, text_key, image_key in _parameter_bindings(choice):
            control = _parameter_field(
                parameter,
                values if choice is active else {},
                text_key=text_key,
                image_key=image_key,
                editing=selected == choice.edit_key,
            )
            if parameter.key == NEGATIVE_KEY:
                negatives.append(Fieldset(control, cls="jouzetsu-workflow-fields", **attributes))
            elif parameter.is_batch_size:
                batches.append(control)
            else:
                settings.append(control)
        groups.append(
            Fieldset(
                *batches,
                Details(
                    Summary(Span("Sampling"), Small(data_setting_summary="true", aria_hidden="true")),
                    Div(*settings, cls="jouzetsu-form-grid jouzetsu-workflow-fields", data_setting_fields="true"),
                    data_sampling="true",
                )
                if settings
                else None,
                data_requires_source="true" if choice.requires_source else None,
                cls="jouzetsu-workflow-fields jouzetsu-studio-settings",
                aria_label="Workflow settings",
                **attributes,
            )
        )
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
        Div(
            *negatives,
            _source_picker(chat, source, crop, mode=mode)
            if any(item.edit or item.requires_source for item in choices)
            else None,
            cls="jouzetsu-studio-source",
        ),
        *groups,
        _resolution_controls()
        if any(item.dimension or item.source_scale_step for _, parameters in schema for item in parameters)
        else None,
        data_workflow_controls="true",
        data_locked_ratio=str(chat.image_draft.locked_ratio)
        if chat.image_draft and chat.image_draft.locked_ratio
        else None,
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
    crop = draft.crop if draft else None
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
            crop = previous.image_generation.crop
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
                    Div(
                        H2(
                            render_icon("image"),
                            "Generate image",
                            cls="jouzetsu-modal-title",
                            id="generate-image-title",
                        ),
                        _workflow_selector(choices, selected, active),
                        close_dialog_button(IMAGE_DIALOG_ID),
                        cls="jouzetsu-dialog-heading",
                    ),
                    cls="jouzetsu-dialog-header",
                ),
                Div(
                    Label(
                        Span(
                            Span("Image prompt", cls="jouzetsu-section-title"),
                            Small(data_image_mode="true", cls="jouzetsu-form-help", aria_hidden="true"),
                            cls="jouzetsu-studio-heading",
                        ),
                        Textarea(
                            _textarea_value(prompt),
                            name="prompt",
                            rows=5,
                            required=True,
                            autofocus=True,
                            placeholder="Describe the image you want…",
                        ),
                        cls="jouzetsu-field jouzetsu-studio-prompt",
                    ),
                    _workflow_controls(chat, choices, selected, inputs, source, crop, active=active),
                    cls="jouzetsu-image-studio",
                ),
                id=_GENERATION_FORM_ID,
                action="/chat/generate-image",
                method="post",
                data_chat_mutation="true",
            ),
            dialog_feedback(always_render=True),
            Div(
                Small(
                    "Draft autosaves to chat",
                    Span(data_image_destination="true"),
                    cls="jouzetsu-form-help jouzetsu-studio-draft",
                ),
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
            cls="jouzetsu-modal-card jouzetsu-studio-card",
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
    images: tuple[ImageAttachment, ...],
    *,
    job_id: str | None = None,
    batch_size: int = 1,
    preview_url: str | None = None,
) -> HTML:
    """Keep the saved or pending grid in place underneath a single live frame."""
    tiles = [_image_link(image, in_message=True) for image in images]
    if job_id is not None and not tiles:
        pending = render_streaming_pending()
        tiles = [Div(pending, aria_hidden="true" if index else None) for index in range(batch_size)]
    return Div(
        Div(
            Img(
                src=preview_url,
                hidden=True,
                alt="Generation preview",
                id="generation-preview",
                data_image_preview=job_id,
            ),
            cls="jouzetsu-generation-tile",
        )
        if job_id is not None
        else None,
        *tiles,
        cls="jouzetsu-image-grid",
        data_image_count=len(tiles),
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
