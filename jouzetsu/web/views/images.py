"""Image previews shared by saved messages and the composer draft."""

from __future__ import annotations

from typing import Final

from ...models import Chat, ImageAttachment, ImageMediaType
from ..html import H2, HTML, A, Button, Dialog, Div, Form, Img, Input, Noscript, Option, P, Select, Small, Textarea
from .controls import close_dialog_button, field
from .feedback import dialog_feedback
from .icons import render_icon
from .model_controls import ModelChoice

_IMAGE_UPLOAD_FORM_ID: Final[str] = "composer-image-upload"
IMAGE_DIALOG_ID: Final[str] = "generate-image-dialog"


def render_generation_dialog(workflows: tuple[ModelChoice, ...]) -> HTML:
    """Keep the private image prompt independent of the shared chat draft."""
    return Dialog(
        Form(
            Div(
                H2("Generate image", cls="jouzetsu-modal-title", id="generate-image-title"),
                close_dialog_button(IMAGE_DIALOG_ID),
                cls="jouzetsu-dialog-heading",
            ),
            field(
                "Workflow",
                Select(
                    *(Option(workflow.label, value=workflow.key) for workflow in workflows),
                    name="workflow",
                    required=True,
                ),
            ),
            field(
                "Image prompt",
                Textarea(
                    name="prompt",
                    rows=5,
                    required=True,
                    autofocus=True,
                    placeholder="Describe the image you want…",
                ),
            ),
            P(
                "Only this prompt is sent to the workflow. The result and prompt will appear in this chat.",
                cls="jouzetsu-form-help",
            ),
            dialog_feedback(always_render=True),
            Div(
                Button("Generate", type="submit", cls="jouzetsu-button jouzetsu-button-primary"),
                cls="jouzetsu-dialog-actions",
            ),
            action="/chat/generate-image",
            method="post",
            data_chat_mutation="true",
            cls="jouzetsu-modal-card jouzetsu-dialog-body",
        ),
        id=IMAGE_DIALOG_ID,
        data_image_dialog="true",
        cls="jouzetsu-dialog",
        aria_labelledby="generate-image-title",
    )


def render_image_gallery(images: tuple[ImageAttachment, ...], *, chat_id: str = "", generated: bool = False) -> HTML:
    """Show protected previews with original-image links and optional draft removal."""

    return Div(
        *(
            Div(
                A(
                    Img(
                        src=f"/images/{image.id}" if generated else f"/images/{image.id}?thumbnail=1",
                        alt=image.name,
                        width=image.width,
                        height=image.height,
                        loading="lazy",
                    ),
                    href=f"/images/{image.id}",
                    target="_blank",
                    rel="noopener",
                    title=f"{image.name} · {image.width:,} × {image.height:,}",
                ),
                Small(image.name, cls="jouzetsu-image-name") if not generated else None,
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
                cls="jouzetsu-image-preview",
                data_image_id=image.id,
            )
            for image in images
        ),
        cls="jouzetsu-image-gallery is-generated" if generated else "jouzetsu-image-gallery",
        data_testid="image-gallery",
    )


def render_image_upload(chat: Chat) -> HTML:
    """Keep uploaded draft attachments on the server before sending a message."""

    return Form(
        render_image_gallery(chat.draft_images, chat_id=chat.id),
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
            accept=",".join(media.value for media in ImageMediaType),
            form=_IMAGE_UPLOAD_FORM_ID,
            aria_label="Add images",
            hidden=True,
            data_testid="image-upload-input",
        ),
        data_image_upload_control="true",
    )
