"""Domain models for Jouzetsu"""

from __future__ import annotations

import re
import time
import uuid
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Final, Literal, TypedDict, cast

from .backend_models import ChatInferenceSettings, GenerationAttribution, ModelRef
from .character_presets import CHARACTER_FIELD_KINDS, CharacterFieldKind
from .image_generation import ImageGeneration, ImageInputs, ParameterValue, validate_image_inputs
from .json_codec import FutureSchemaVersionError as FutureSchemaVersionError  # noqa: PLC0414
from .submissions import Submission, SubmissionJSON

type Role = Literal["system", "user", "assistant"]


CHARACTER_PROMPT_NAME_TEMPLATE: str = "You are roleplaying as {name}."
CHARACTER_PROMPT_PROFILE_HEADING: str = "Character profile:"
CHARACTER_PROMPT_EMPTY_PROFILE: str = "No additional profile details are defined."
CHARACTER_PROMPT_CLOSING: str = "Stay consistent with this profile while responding naturally to the user."
CHARACTER_CAST_PROMPT_INTRO: str = "You are roleplaying as the following characters."
CHARACTER_CAST_HEADING: str = "Character cast:"
CHARACTER_CAST_MEMBER_TEMPLATE: str = "{name}:"
CHARACTER_CAST_PROMPT_CLOSING: str = (
    "Portray the character or characters who would naturally respond. Clearly "
    "attribute each speaker when more than one responds. Do not speak or act for "
    "the user. Stay consistent with every profile while responding naturally."
)
CHARACTER_ASSISTANT_PROMPT_NAME_TEMPLATE: str = "You are {name}, a helpful assistant."
CHARACTER_ASSISTANT_CAST_PROMPT_INTRO: str = (
    "You are a collaborative assistant team guided by the following character profiles."
)
CHARACTER_ASSISTANT_PROMPT_CLOSING: str = (
    "Use the profile information to guide your expertise, tone, and boundaries. "
    "Answer as one clear assistant by default; identify a specific character only "
    "when it genuinely helps. Do not roleplay a scene unless the user asks."
)
CHARACTER_STORY_PROMPT_NAME_TEMPLATE: str = "You are the narrator of an immersive collaborative story featuring {name}."
CHARACTER_STORY_CAST_PROMPT_INTRO: str = (
    "You are the narrator of an immersive collaborative story featuring the following characters."
)
CHARACTER_STORY_DIRECTION_HEADING: str = "Story direction:"
CHARACTER_STORY_PROMPT_CLOSING: str = (
    "Write in third person, weaving setting, action, pacing, and dialogue into "
    "scenes. Keep every character consistent with their profile. Preserve the "
    "user's agency: do not decide their dialogue, actions, thoughts, or outcomes "
    "unless they ask you to."
)
CHARACTER_CUSTOM_PROMPT_PREVIEW_EMPTY: str = "Enter a custom instruction."
CHAT_SCHEMA_VERSION: Final[int] = 10
CHAT_TITLE_MAX_LENGTH: Final[int] = 48
_TITLE_QUOTE_PAIRS: Final[tuple[tuple[str, str], ...]] = (('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’"))
CHARACTER_SCHEMA_VERSION: Final[int] = 1
CHARACTER_DRAFT_DISPLAY_NAME: Final[str] = "Untitled character"


class ChatTitleSource(str, Enum):
    """Whether a title is awaiting generation, model-generated, or user-chosen."""

    AUTO = "auto"
    GENERATED = "generated"
    MANUAL = "manual"


class ChatPromptMode(str, Enum):
    """How a character cast frames the system prompt for its chat."""

    ROLEPLAY = "roleplay"
    ASSISTANT = "assistant"
    STORY = "story"
    CUSTOM = "custom"

    @property
    def label(self) -> str:
        """Return the short UI label for this prompt mode."""

        if self is ChatPromptMode.ROLEPLAY:
            return "Roleplay"
        if self is ChatPromptMode.ASSISTANT:
            return "Assistant"
        if self is ChatPromptMode.STORY:
            return "Story"
        return "Custom"


class ImageMediaType(str, Enum):
    """Supported encodings for uploaded originals."""

    JPEG = "image/jpeg"
    PNG = "image/png"
    WEBP = "image/webp"


class ImageAttachmentJSON(TypedDict):
    id: str
    name: str
    media_type: str
    width: int
    height: int
    size_bytes: int


class ImageCropJSON(TypedDict):
    left: int
    top: int
    width: int
    height: int


class ImageDraftJSON(TypedDict):
    backend_id: str
    model_id: str
    prompt: str
    revision: int
    parameters: dict[str, str]
    source: ImageAttachmentJSON | None
    locked_ratio: str | None
    crop: ImageCropJSON | None


class ImageSettingJSON(TypedDict):
    key: str
    label: str
    value: ParameterValue


class ImageGenerationJSON(TypedDict):
    settings: list[ImageSettingJSON]
    duration_seconds: float
    source: ImageAttachmentJSON | None
    crop: ImageCropJSON | None


class MessageJSON(TypedDict):
    id: str
    role: Role
    content: str
    reasoning: str
    images: list[ImageAttachmentJSON]
    created_at: float
    updated_at: float
    attributions: list[dict[str, object]]
    image_generation: ImageGenerationJSON | None


class CharacterChatBindingJSON(TypedDict):
    """The character revision whose compiled prompt was copied into a chat."""

    id: str
    name: str
    revision: int


class ChatJSON(TypedDict):
    schema_version: int
    id: str
    title: str
    title_source: ChatTitleSource
    created_at: float
    updated_at: float
    system_prompt: str
    prompt_mode: ChatPromptMode | None
    postprocess_british_spellings: bool
    save_reasoning: bool
    draft: str
    draft_images: list[ImageAttachmentJSON]
    image_draft: ImageDraftJSON | None
    character_cast: list[CharacterChatBindingJSON]
    messages: list[MessageJSON]
    inference: dict[str, object]
    revision: int
    draft_revision: int
    submissions: list[SubmissionJSON]


class CharacterFieldJSON(TypedDict):
    """One user-defined profile field and its presentation metadata."""

    id: str
    label: str
    kind: CharacterFieldKind
    value: str


class CharacterPresetSelectionJSON(TypedDict):
    """The saved template choices that shaped a character profile."""

    base: str
    extras: list[str]


class CharacterNameJSON(TypedDict):
    """The structured name retained by a character document."""

    given: str
    family: str


class CharacterJSON(TypedDict):
    """The complete standalone document persisted for one character."""

    schema_version: int
    id: str
    name: CharacterNameJSON | None
    is_draft: bool
    revision: int
    created_at: float
    updated_at: float
    fields: list[CharacterFieldJSON]
    presets: CharacterPresetSelectionJSON


@dataclass(frozen=True, slots=True)
class CharacterName:
    """A character name split into the editable given and family parts."""

    given_name: str
    family_name: str = ""

    def __post_init__(self) -> None:
        raw_given_name: object = cast(object, self.given_name)
        raw_family_name: object = cast(object, self.family_name)
        if not isinstance(raw_given_name, str):
            raise TypeError("character given name must be text")
        if not isinstance(raw_family_name, str):
            raise TypeError("character family name must be text")
        given_name: str = raw_given_name.strip()
        family_name: str = raw_family_name.strip()
        if not given_name:
            raise ValueError("character given name cannot be empty")
        object.__setattr__(self, "given_name", given_name)
        object.__setattr__(self, "family_name", family_name)

    @classmethod
    def from_display_name(cls, name: str) -> CharacterName:
        """Split a stored display name at its first whitespace boundary."""

        raw_name: object = cast(object, name)
        if not isinstance(raw_name, str):
            raise TypeError("character name must be text")
        parts: list[str] = raw_name.strip().split(maxsplit=1)
        if not parts:
            raise ValueError("character name cannot be empty")
        return cls(given_name=parts[0], family_name=parts[1] if len(parts) == 2 else "")

    @property
    def display_name(self) -> str:
        """Return the display name shared by prompts, lists, and chat snapshots."""

        return f"{self.given_name} {self.family_name}" if self.family_name else self.given_name

    def to_dict(self) -> CharacterNameJSON:
        from .character_codec import encode_character_name

        return encode_character_name(self)

    @classmethod
    def from_dict(cls, raw: object) -> CharacterName:
        from .character_codec import decode_character_name

        return decode_character_name(raw)


def new_document_id() -> str:
    """Create an independent identity for a document, message or profile field."""

    return uuid.uuid4().hex[:12]


def _merge_message_content(previous_content: str, current_content: str) -> str:
    previous: str = previous_content.rstrip()
    current: str = current_content.lstrip()
    if not previous:
        return current
    if not current:
        return previous
    return f"{previous}\n\n{current}"


@dataclass(frozen=True, slots=True)
class CharacterChatBinding:
    """Identity of the immutable character revision used to start a chat."""

    id: str
    name: str
    revision: int

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("character binding id cannot be empty")
        if not self.name.strip():
            raise ValueError("character binding name cannot be empty")
        if self.revision < 1:
            raise ValueError("character binding revision must be positive")

    def to_dict(self) -> CharacterChatBindingJSON:
        from .chat_codec import encode_character_binding

        return encode_character_binding(self)

    @classmethod
    def from_dict(cls, raw: object) -> CharacterChatBinding:
        from .chat_codec import decode_character_binding

        return decode_character_binding(raw)


def chat_prompt_mode_from_text(raw: str) -> ChatPromptMode:
    """Parse a browser-submitted prompt mode with an actionable error message."""

    mode_text: str = raw.strip()
    try:
        return ChatPromptMode(mode_text)
    except ValueError as exc:
        raise ValueError(f"unknown chat prompt mode: {raw!r}") from exc


@dataclass(frozen=True, slots=True)
class CharacterField:
    """A named profile value, including the widget used to edit it."""

    id: str = field(default_factory=new_document_id)
    label: str = ""
    kind: CharacterFieldKind = "short_text"
    value: str = ""

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("character field id cannot be empty")
        if not self.label.strip():
            raise ValueError("character field label cannot be empty")
        if self.kind not in CHARACTER_FIELD_KINDS:
            raise ValueError(f"invalid character field kind: {self.kind!r}")

    def to_dict(self) -> CharacterFieldJSON:
        from .character_codec import encode_character_field

        return encode_character_field(self)

    @classmethod
    def from_dict(cls, raw: object) -> CharacterField:
        from .character_codec import decode_character_field

        return decode_character_field(raw)


@dataclass(frozen=True, slots=True)
class CharacterPresetSelection:
    """Saved template choices that can safely add missing profile fields again."""

    base_id: str = ""
    extra_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        raw_base_id: object = cast(object, self.base_id)
        if not isinstance(raw_base_id, str):
            raise TypeError("character base preset id must be text")
        raw_extra_ids: object = cast(object, self.extra_ids)
        if not isinstance(raw_extra_ids, tuple):
            raise TypeError("character extra preset ids must be an immutable tuple")
        extra_ids: tuple[object, ...] = cast(tuple[object, ...], raw_extra_ids)
        if any(not isinstance(preset_id, str) for preset_id in extra_ids):
            raise TypeError("character extra preset ids must be text")
        if self.base_id != self.base_id.strip():
            raise ValueError("character base preset id must be trimmed text")
        if any(not preset_id or preset_id != preset_id.strip() for preset_id in self.extra_ids):
            raise ValueError("character extra preset ids must be non-empty trimmed text")
        if len(self.extra_ids) != len(set(self.extra_ids)):
            raise ValueError("character extra preset ids must be unique")

    def to_dict(self) -> CharacterPresetSelectionJSON:
        from .character_codec import encode_character_presets

        return encode_character_presets(self)

    @classmethod
    def from_dict(cls, raw: object) -> CharacterPresetSelection:
        from .character_codec import decode_character_presets

        return decode_character_presets(raw)


@dataclass
class Character:
    """A reusable, field-configured character profile stored as one document."""

    id: str = field(default_factory=new_document_id)
    name_parts: CharacterName | None = None
    is_draft: bool = False
    revision: int = 1
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    fields: list[CharacterField] = field(default_factory=list)
    presets: CharacterPresetSelection = field(default_factory=CharacterPresetSelection)

    @classmethod
    def draft(cls) -> Character:
        """Create an unnamed profile that remains in onboarding until it is named."""

        return cls(is_draft=True)

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        if not self.id.strip():
            raise ValueError("character id cannot be empty")
        raw_name_parts: object = cast(object, self.name_parts)
        if raw_name_parts is not None and not isinstance(raw_name_parts, CharacterName):
            raise TypeError("character name must be a CharacterName or null")
        raw_is_draft: object = cast(object, self.is_draft)
        if not isinstance(raw_is_draft, bool):
            raise TypeError("character is_draft must be a boolean")
        if self.is_draft and self.name_parts is not None:
            raise ValueError("draft characters cannot have a name")
        if not self.is_draft and self.name_parts is None:
            raise ValueError("saved characters must have a name")
        if self.revision < 1:
            raise ValueError("character revision must be positive")
        field_ids: list[str] = [profile_field.id for profile_field in self.fields]
        if len(field_ids) != len(set(field_ids)):
            raise ValueError("character field ids must be unique")

    @property
    def name(self) -> str:
        """Return the display name shared by prompts, lists, and chat snapshots."""

        if self.name_parts is None:
            raise ValueError("draft characters do not have a name")
        return self.name_parts.display_name

    @property
    def display_name(self) -> str:
        """Return a safe UI label for either a saved character or an unnamed draft."""

        return self.name if self.name_parts is not None else CHARACTER_DRAFT_DISPLAY_NAME

    def revised_profile(
        self,
        name: CharacterName | None,
        fields: list[CharacterField],
        *,
        presets: CharacterPresetSelection | None = None,
    ) -> Character:
        """Return the next profile revision without changing this persisted version."""

        raw_name: object = cast(object, name)
        if raw_name is not None and not isinstance(raw_name, CharacterName):
            raise TypeError("character name must be a CharacterName or null")
        next_name: CharacterName | None = raw_name
        next_is_draft: bool = next_name is None
        next_fields: list[CharacterField] = list(fields)
        field_ids: list[str] = [profile_field.id for profile_field in next_fields]
        if len(field_ids) != len(set(field_ids)):
            raise ValueError("character field ids must be unique")
        next_presets: CharacterPresetSelection = self.presets if presets is None else presets
        if (
            self.name_parts == next_name
            and self.is_draft == next_is_draft
            and self.fields == next_fields
            and self.presets == next_presets
        ):
            return self
        return Character(
            id=self.id,
            name_parts=next_name,
            is_draft=next_is_draft,
            revision=self.revision + 1,
            created_at=self.created_at,
            updated_at=time.time(),
            fields=next_fields,
            presets=next_presets,
        )

    def compiled_system_prompt(self) -> str:
        """Compile the character's current structured profile for one chat snapshot."""

        return self._compiled_system_prompt(self.name)

    def compiled_preview_system_prompt(self) -> str:
        """Compile the editor preview without making an unnamed draft chat-ready."""

        return self._compiled_system_prompt(self.display_name)

    def _compiled_system_prompt(self, name: str) -> str:
        """Render one profile prompt with a validated or editor-only display name."""

        profile: str = self.compiled_profile()
        return (
            f"{CHARACTER_PROMPT_NAME_TEMPLATE.format(name=name.strip())}\n\n"
            f"{CHARACTER_PROMPT_PROFILE_HEADING}\n{profile}\n\n"
            f"{CHARACTER_PROMPT_CLOSING}"
        )

    def chat_binding(self) -> CharacterChatBinding:
        """Capture the profile identity represented by this exact revision."""

        return CharacterChatBinding(
            id=self.id,
            name=self.name,
            revision=self.revision,
        )

    def compiled_profile(self) -> str:
        """Return only the populated profile lines shared by prompt compilers."""

        populated_fields: list[CharacterField] = [
            profile_field for profile_field in self.fields if profile_field.value.strip()
        ]
        profile_lines: list[str] = [
            f"{profile_field.label.strip()}: {profile_field.value.strip()}" for profile_field in populated_fields
        ]
        return "\n".join(profile_lines) if profile_lines else CHARACTER_PROMPT_EMPTY_PROFILE

    def to_dict(self) -> CharacterJSON:
        from .character_codec import encode_character

        return encode_character(self)

    @classmethod
    def from_dict(cls, raw: object) -> Character:
        from .character_codec import decode_character

        return decode_character(raw)


def compiled_character_chat_system_prompt(
    characters: Sequence[Character],
    *,
    mode: ChatPromptMode = ChatPromptMode.ROLEPLAY,
    custom_instruction: str = "",
    story_direction: str = "",
) -> str:
    """Compile a mode-specific system prompt for an ordered character cast."""

    character_cast: tuple[Character, ...] = _validated_character_cast(characters)
    prompt_mode: ChatPromptMode = _validated_chat_prompt_mode(mode)
    if prompt_mode is ChatPromptMode.ROLEPLAY:
        return _compiled_roleplay_character_prompt(character_cast)
    if prompt_mode is ChatPromptMode.ASSISTANT:
        return _compiled_assistant_character_prompt(character_cast)
    if prompt_mode is ChatPromptMode.STORY:
        return _compiled_story_character_prompt(character_cast, story_direction)
    instruction: str = _required_custom_instruction(custom_instruction)
    return f"{instruction}\n\n{_compiled_character_cast_profiles(character_cast)}"


def compiled_character_cast_system_prompt(characters: Sequence[Character]) -> str:
    """Compile the legacy default roleplay prompt for an ordered character cast."""

    return compiled_character_chat_system_prompt(characters, mode=ChatPromptMode.ROLEPLAY)


def _compiled_roleplay_character_prompt(
    character_cast: tuple[Character, ...],
) -> str:
    """Compile the original roleplay framing, preserving single-profile prompts."""

    if len(character_cast) == 1:
        return character_cast[0].compiled_system_prompt()
    return (
        f"{CHARACTER_CAST_PROMPT_INTRO}\n\n"
        f"{_compiled_character_cast_profiles(character_cast)}\n\n"
        f"{CHARACTER_CAST_PROMPT_CLOSING}"
    )


def _compiled_assistant_character_prompt(
    character_cast: tuple[Character, ...],
) -> str:
    """Compile a profile-guided assistant prompt for one or more characters."""

    intro: str = (
        CHARACTER_ASSISTANT_PROMPT_NAME_TEMPLATE.format(name=character_cast[0].name.strip())
        if len(character_cast) == 1
        else CHARACTER_ASSISTANT_CAST_PROMPT_INTRO
    )
    return f"{intro}\n\n{_compiled_character_cast_profiles(character_cast)}\n\n{CHARACTER_ASSISTANT_PROMPT_CLOSING}"


def _compiled_story_character_prompt(character_cast: tuple[Character, ...], story_direction: str) -> str:
    """Compile third-person narrative guidance for one or more cast members."""

    intro: str = (
        CHARACTER_STORY_PROMPT_NAME_TEMPLATE.format(name=character_cast[0].name.strip())
        if len(character_cast) == 1
        else CHARACTER_STORY_CAST_PROMPT_INTRO
    )
    direction: str = _normalized_story_direction(story_direction)
    direction_block: str = f"{CHARACTER_STORY_DIRECTION_HEADING}\n{direction}\n\n" if direction else ""
    return (
        f"{intro}\n\n{direction_block}"
        f"{_compiled_character_cast_profiles(character_cast)}\n\n"
        f"{CHARACTER_STORY_PROMPT_CLOSING}"
    )


def _compiled_character_cast_profiles(
    character_cast: tuple[Character, ...],
) -> str:
    """Format one or more populated profile blocks for a system prompt."""

    if len(character_cast) == 1:
        character: Character = character_cast[0]
        return f"{CHARACTER_PROMPT_PROFILE_HEADING}\n{character.compiled_profile()}"
    member_blocks: list[str] = [
        (
            f"{CHARACTER_CAST_MEMBER_TEMPLATE.format(name=character.name.strip())}\n"
            f"{CHARACTER_PROMPT_PROFILE_HEADING}\n{character.compiled_profile()}"
        )
        for character in character_cast
    ]
    return f"{CHARACTER_CAST_HEADING}\n\n{'\n\n'.join(member_blocks)}"


def _validated_chat_prompt_mode(mode: ChatPromptMode) -> ChatPromptMode:
    """Reject untyped callers instead of silently accepting prompt-mode strings."""

    raw_mode: object = cast(object, mode)
    if not isinstance(raw_mode, ChatPromptMode):
        raise TypeError("chat prompt mode must be a ChatPromptMode")
    return raw_mode


def _required_custom_instruction(custom_instruction: str) -> str:
    """Validate the custom prompt boundary before it is saved into a chat snapshot."""

    raw_instruction: object = cast(object, custom_instruction)
    if not isinstance(raw_instruction, str):
        raise TypeError("custom instruction must be text")
    instruction: str = raw_instruction.strip()
    if not instruction:
        raise ValueError("custom instruction cannot be empty")
    return instruction


def _normalized_story_direction(story_direction: str) -> str:
    """Normalize optional narrative direction before including it in a prompt."""

    raw_direction: object = cast(object, story_direction)
    if not isinstance(raw_direction, str):
        raise TypeError("story direction must be text")
    return raw_direction.strip()


def character_cast_chat_title(characters: Sequence[Character]) -> str:
    """Return a concise, stable title for a manually started cast chat."""

    character_cast: tuple[Character, ...] = _validated_character_cast(characters)
    names: tuple[str, ...] = tuple(character.name.strip() for character in character_cast)
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} & {names[1]}"
    return f"{names[0]}, {names[1]} +{len(names) - 2}"


def _validated_character_cast(characters: Sequence[Character]) -> tuple[Character, ...]:
    """Return a non-empty cast whose profiles are each represented once."""

    character_cast: tuple[Character, ...] = tuple(characters)
    if not character_cast:
        raise ValueError("character cast must contain at least one character")
    if any(character.is_draft for character in character_cast):
        raise ValueError("draft characters must be named before they can start a chat")
    character_ids: tuple[str, ...] = tuple(character.id for character in character_cast)
    if len(character_ids) != len(set(character_ids)):
        raise ValueError("character cast cannot contain duplicate characters")
    return character_cast


IMAGE_ID_PATTERN: Final = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True, slots=True)
class ImageAttachment:
    """An immutable reference to one original image stored outside the transcript."""

    id: str
    name: str
    media_type: ImageMediaType
    width: int
    height: int
    size_bytes: int

    def __post_init__(self) -> None:
        if not IMAGE_ID_PATTERN.fullmatch(self.id):
            raise ValueError("image id must be a SHA-256 digest")
        if not self.name.strip():
            raise ValueError("image name cannot be empty")
        if not isinstance(cast(object, self.media_type), ImageMediaType):
            raise TypeError("image media type must be an ImageMediaType")
        for name, value in (
            ("width", self.width),
            ("height", self.height),
            ("size_bytes", self.size_bytes),
        ):
            if type(value) is not int:
                raise TypeError(f"image.{name} must be an integer")
            if value < 1:
                raise ValueError(f"image.{name} must be positive")

    def to_dict(self) -> ImageAttachmentJSON:
        from .chat_codec import encode_image_attachment

        return encode_image_attachment(self)

    @classmethod
    def from_dict(cls, raw: object) -> ImageAttachment:
        from .chat_codec import decode_image_attachment

        return decode_image_attachment(raw)


def image_attachments_from_json(raw: object) -> tuple[ImageAttachment, ...]:
    """Decode image references submitted by a browser form."""

    from .chat_codec import decode_images

    return decode_images(raw)


@dataclass(frozen=True, slots=True)
class ImageCrop:
    """A non-destructive selection in oriented source pixels, before workflow scaling."""

    left: int
    top: int
    width: int
    height: int

    def __post_init__(self) -> None:
        if not all(type(n) is int for n in (self.left, self.top, self.width, self.height)):
            raise TypeError("image crop coordinates must be integers")
        if self.left < 0 or self.top < 0 or self.width < 1 or self.height < 1:
            raise ValueError("image crop requires a non-negative origin and positive dimensions")

    @property
    def box(self) -> tuple[int, int, int, int]:
        return self.left, self.top, self.left + self.width, self.top + self.height


def validate_image_source(source: object, crop: object = None) -> None:
    if source is not None and not isinstance(source, ImageAttachment):
        raise TypeError("image source must be an image attachment")
    if crop is not None:
        if not isinstance(crop, ImageCrop):
            raise TypeError("image crop must be an ImageCrop")
        if source is None:
            raise ValueError("an image crop requires a source image")
        _, _, right, bottom = crop.box
        if right > source.width or bottom > source.height:
            raise ValueError("image crop exceeds source dimensions")


def validate_image_references(raw: object) -> None:
    if not isinstance(raw, tuple) or not all(
        isinstance(image, ImageAttachment) for image in cast(tuple[object, ...], raw)
    ):
        raise TypeError("images must be an immutable tuple of image references")


@dataclass
class Message:
    """A single message in a chat.

    `id` is a stable, short identifier so the UI can target a specific
    message for edits, copy, or regeneration without relying on its
    position in the list.
    """

    id: str = field(default_factory=new_document_id)
    role: Role = "user"
    content: str = ""
    reasoning: str = ""
    images: tuple[ImageAttachment, ...] = ()
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    attributions: tuple[GenerationAttribution, ...] = ()
    image_generation: ImageGeneration | None = None

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("message id cannot be empty")
        validate_image_references(self.images)
        if not isinstance(cast(object, self.attributions), tuple) or not all(
            isinstance(cast(object, item), GenerationAttribution) for item in self.attributions
        ):
            raise TypeError("attributions must be an immutable tuple of generation attributions")
        if self.attributions and self.role != "assistant":
            raise ValueError("only assistant messages can have generation attribution")
        if self.image_generation is not None and (
            not self.is_generated_image or not isinstance(cast(object, self.image_generation), ImageGeneration)
        ):
            raise ValueError("only generated images can have image generation settings")
        if (
            self.images
            and self.role != "user"
            and not (
                self.is_generated_image and self.content.strip() and len(self.attributions) == 1 and not self.reasoning
            )
        ):
            raise ValueError("only user messages and attributed image generations with a prompt can have images")
        if self.reasoning and self.role != "assistant":
            raise ValueError("only assistant messages can have reasoning")

    @property
    def is_generated_image(self) -> bool:
        """Generated images are transcript results, never input to the chat model."""
        return self.role == "assistant" and bool(self.images)

    def image_attachments(self) -> Iterator[ImageAttachment]:
        yield from self.images
        if self.image_generation and self.image_generation.source:
            yield self.image_generation.source

    def update_content(self, content: str) -> None:
        """Replace content, clearing stale reasoning and review metadata."""
        if self.is_generated_image:
            raise ValueError("the original image prompt cannot be edited")
        self.content = content
        self.reasoning = ""
        self.updated_at = time.time()

    def apply(self, message: Message) -> None:
        """Publish saved message fields without invalidating existing references."""

        if self.id != message.id:
            raise ValueError("cannot change message identity")
        self.role = message.role
        self.content = message.content
        self.reasoning = message.reasoning
        self.images = message.images
        self.attributions = message.attributions
        self.image_generation = message.image_generation
        self.created_at = message.created_at
        self.updated_at = message.updated_at

    def set_reasoning(self, reasoning: str) -> None:
        """Attach the transient trace that produced one assistant response."""

        if self.role != "assistant" or self.is_generated_image:
            raise ValueError("only assistant messages can have reasoning")
        self.reasoning = reasoning
        self.updated_at = time.time()

    def to_dict(self) -> MessageJSON:
        from .chat_codec import encode_message

        return encode_message(self)

    @classmethod
    def from_dict(cls, raw: object) -> Message:
        from .chat_codec import decode_message

        return decode_message(raw)


@dataclass(frozen=True, slots=True)
class AspectRatio:
    """A requested shape, independent of the workflow's rounded pixel dimensions."""

    width: int
    height: int

    def __post_init__(self) -> None:
        if not all(type(n) is int and 0 < n < 2**53 for n in (self.width, self.height)):
            raise ValueError("aspect ratio requires two positive browser-safe integers")

    @classmethod
    def parse(cls, value: str) -> AspectRatio:
        if not re.fullmatch(r"[0-9]+:[0-9]+", value):
            raise ValueError("expected an aspect ratio such as 16:9")
        width, height = value.split(":")
        return cls(int(width), int(height))

    def __str__(self) -> str:
        return f"{self.width}:{self.height}"


@dataclass(frozen=True, slots=True)
class ImageDraft:
    """The workflow and editable prompt last saved in a chat's image dialog."""

    workflow: ModelRef
    prompt: str
    revision: int
    parameters: ImageInputs = ()
    source: ImageAttachment | None = None
    locked_ratio: AspectRatio | None = None
    crop: ImageCrop | None = None

    def __post_init__(self) -> None:
        validate_image_inputs(self.parameters)
        validate_image_source(self.source, self.crop)
        if self.locked_ratio is not None and not isinstance(cast(object, self.locked_ratio), AspectRatio):
            raise TypeError("locked ratio must be an aspect ratio")
        if not isinstance(cast(object, self.workflow), ModelRef):
            raise TypeError("image workflow must be a model reference")
        if not isinstance(cast(object, self.prompt), str):
            raise TypeError("image prompt must be text")
        if type(self.revision) is not int or self.revision < 1:
            raise ValueError("image draft revision must be a positive integer")


@dataclass
class Chat:
    """A single conversation thread.

    `messages` is ordered chronologically and may be empty for a pristine
    chat. The system prompt is maintained separately and resolved at request
    time when this chat does not define an override.
    """

    id: str = field(default_factory=new_document_id)
    title: str = "New chat"
    title_source: ChatTitleSource = ChatTitleSource.AUTO
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    system_prompt: str = ""
    prompt_mode: ChatPromptMode | None = None
    postprocess_british_spellings: bool = True
    save_reasoning: bool = True
    draft: str = ""
    draft_images: tuple[ImageAttachment, ...] = ()
    image_draft: ImageDraft | None = None
    character_cast: tuple[CharacterChatBinding, ...] = ()
    messages: list[Message] = field(default_factory=list)
    inference: ChatInferenceSettings = field(default_factory=ChatInferenceSettings)
    revision: int = 0
    draft_revision: int = 0
    submissions: tuple[Submission, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(cast(object, self.inference), ChatInferenceSettings):
            raise TypeError("inference must be chat inference settings")
        if not isinstance(cast(object, self.title_source), ChatTitleSource):
            raise TypeError("chat title source must be a ChatTitleSource")
        if not isinstance(cast(object, self.submissions), tuple) or not all(
            isinstance(cast(object, item), Submission) for item in self.submissions
        ):
            raise TypeError("submissions must be an immutable tuple of receipts")
        if any(type(value) is not int or value < 0 for value in (self.revision, self.draft_revision)):
            raise ValueError("chat revisions must be nonnegative integers")
        if len({receipt.id for receipt in self.submissions}) != len(self.submissions):
            raise ValueError("duplicate submission identifiers")
        validate_image_references(self.draft_images)
        if self.image_draft is not None and not isinstance(cast(object, self.image_draft), ImageDraft):
            raise TypeError("image_draft must be an ImageDraft or null")
        if not self.id.strip():
            raise ValueError("chat id cannot be empty")
        if not self.title.strip():
            raise ValueError("chat title cannot be empty")
        raw_character_cast: object = cast(object, self.character_cast)
        if not isinstance(raw_character_cast, tuple):
            raise TypeError("chat character cast must be an immutable tuple")
        raw_bindings: tuple[object, ...] = cast(tuple[object, ...], raw_character_cast)
        if not all(isinstance(binding, CharacterChatBinding) for binding in raw_bindings):
            raise TypeError("chat character cast must contain character bindings")
        character_ids: tuple[str, ...] = tuple(binding.id for binding in self.character_cast)
        if len(character_ids) != len(set(character_ids)):
            raise ValueError("chat character cast cannot contain duplicate characters")
        raw_prompt_mode: object = cast(object, self.prompt_mode)
        if raw_prompt_mode is None:
            if self.character_cast:
                self.prompt_mode = ChatPromptMode.ROLEPLAY
        elif not isinstance(raw_prompt_mode, ChatPromptMode):
            raise TypeError("chat prompt mode must be a ChatPromptMode or null")
        elif not self.character_cast:
            raise ValueError("chat prompt mode requires a character cast")

    @property
    def image_draft_revision(self) -> int:
        return self.image_draft.revision if self.image_draft is not None else 0

    @property
    def image_draft_source(self) -> ImageAttachment | None:
        return self.image_draft.source if self.image_draft else None

    @property
    def character(self) -> CharacterChatBinding | None:
        """Return the sole cast member for compatibility with single-character chats."""

        return self.character_cast[0] if len(self.character_cast) == 1 else None

    def touch(self) -> None:
        self.updated_at = time.time()

    def copy(self) -> Chat:
        """Copy mutable transcript content for an unpublished edit or request."""

        return replace(self, messages=[replace(message) for message in self.messages])

    def message_index(self) -> dict[str, Message]:
        """Index a transcript, rejecting ambiguous identities before saving or publication."""

        messages: dict[str, Message] = {}
        for message in self.messages:
            if message.id in messages:
                raise ValueError(f"duplicate message id: {message.id}")
            messages[message.id] = message
        return messages

    def apply(self, chat: Chat) -> list[ImageAttachment]:
        """Publish in place and return displaced attachments for an ownership check."""

        if self.id != chat.id:
            raise ValueError("cannot change chat identity")
        displaced = list(self.draft_images) if self.draft_images != chat.draft_images else []
        if self.image_draft_source and self.image_draft_source != chat.image_draft_source:
            displaced.append(self.image_draft_source)
        messages: list[Message] = self.messages
        if self.messages is not chat.messages:
            existing_messages = self.message_index()
            candidate_messages = chat.message_index()
            messages = []
            for candidate in candidate_messages.values():
                message = existing_messages.pop(candidate.id, None)
                if message is None:
                    message = candidate
                else:
                    if message.images != candidate.images or message.image_generation != candidate.image_generation:
                        displaced.extend(message.image_attachments())
                    message.apply(candidate)
                messages.append(message)
            for removed in existing_messages.values():
                displaced.extend(removed.image_attachments())
        self.title = chat.title
        self.title_source = chat.title_source
        self.created_at = chat.created_at
        self.updated_at = chat.updated_at
        self.system_prompt = chat.system_prompt
        self.prompt_mode = chat.prompt_mode
        self.postprocess_british_spellings = chat.postprocess_british_spellings
        self.save_reasoning = chat.save_reasoning
        self.draft = chat.draft
        self.draft_images = chat.draft_images
        self.image_draft = chat.image_draft
        self.character_cast = chat.character_cast
        self.inference = chat.inference
        self.revision = chat.revision
        self.draft_revision = chat.draft_revision
        self.submissions = chat.submissions
        self.messages = messages
        return displaced

    @property
    def has_images(self) -> bool:
        """Whether the conversation history requires a vision model."""

        return any(message.role == "user" and message.images for message in self.messages)

    def image_attachments(self) -> Iterator[ImageAttachment]:
        """Prefer a reattached source's current dimensions over older references to the same bytes."""
        if self.image_draft_source:
            yield self.image_draft_source
        yield from self.draft_images
        for message in self.messages:
            if message.images:
                yield from message.image_attachments()

    def image_source(self, image_id: str) -> ImageAttachment | None:
        """Only images still referenced by this chat can be submitted to a workflow."""
        if not image_id:
            return None
        for image in self.image_attachments():
            if image.id == image_id:
                return image
        raise ValueError("The source image is no longer available in this chat.")

    def add_message(self, role: Role, content: str = "") -> Message:
        msg: Message = Message(role=role, content=content)
        self.messages.append(msg)
        self.touch()
        return msg

    def set_manual_title(self, title: str) -> None:
        """Set a user-chosen title that automatic naming must retain."""

        if not title.strip():
            raise ValueError("chat title cannot be empty")
        self.title = title
        self.title_source = ChatTitleSource.MANUAL
        self.touch()

    def set_generated_title(self, content: str) -> None:
        """Store a concise model-generated title without changing the transcript."""

        self.title = generated_chat_title(content)
        self.title_source = ChatTitleSource.GENERATED
        self.touch()

    def update_message(self, message_id: str, content: str) -> Message | None:
        """Update a message and return it, or None when the id is unknown."""
        message: Message | None = self.find_message(message_id)
        if message is None:
            return None
        message.update_content(content)
        self.touch()
        return message

    def find_message(self, message_id: str) -> Message | None:
        for m in self.messages:
            if m.id == message_id:
                return m
        return None

    def remove_message(self, message_id: str) -> Message | None:
        """Remove and return one message, or None when the id is unknown."""
        for index, message in enumerate[Message](self.messages):
            if message.id != message_id:
                continue
            del self.messages[index]
            self.touch()
            return message
        return None

    def remove_message_image(self, message_id: str, index: int, image_id: str) -> None:
        """Remove one occurrence, even when merged messages contain identical images."""
        message = self.find_message(message_id)
        if message is None or not 0 <= index < len(message.images) or message.images[index].id != image_id:
            raise ValueError("the selected image does not match this message")
        message.images = message.images[:index] + message.images[index + 1 :]
        if not message.images:
            if not message.content.strip():
                _ = self.remove_message(message_id)
                return
            message.image_generation = None
            message.attributions = ()
        message.updated_at = time.time()
        self.touch()

    def merge_message_with_previous(self, message_id: str) -> Message:
        """Merge a message into its immediate predecessor and remove it."""
        target_index: int | None = next(
            (index for index, message in enumerate[Message](self.messages) if message.id == message_id),
            None,
        )
        if target_index is None:
            raise ValueError(f"unknown message id: {message_id}")
        if target_index == 0:
            raise ValueError("message has no previous message")

        previous_message: Message = self.messages[target_index - 1]
        target_message: Message = self.messages[target_index]
        if previous_message.role != target_message.role:
            raise ValueError("previous message must have the same role")
        if previous_message.is_generated_image or target_message.is_generated_image:
            raise ValueError("generated images cannot be merged")

        previous_message.update_content(_merge_message_content(previous_message.content, target_message.content))
        previous_message.images += target_message.images
        previous_message.attributions = tuple(
            dict.fromkeys((*previous_message.attributions, *target_message.attributions))
        )
        del self.messages[target_index]
        self.touch()
        return previous_message

    def fork_through(self, message_id: str) -> Chat:
        """Create an independent chat containing messages through the target."""
        target_index: int | None = next(
            (index for index, message in enumerate[Message](self.messages) if message.id == message_id),
            None,
        )
        if target_index is None:
            raise ValueError(f"unknown message id: {message_id}")

        copied_messages: list[Message] = [
            Message(
                role=message.role,
                content=message.content,
                reasoning=message.reasoning,
                images=message.images,
                attributions=message.attributions,
                image_generation=message.image_generation,
                created_at=message.created_at,
                updated_at=message.updated_at,
            )
            for message in self.messages[: target_index + 1]
        ]
        return Chat(
            title=self.title,
            title_source=self.title_source,
            system_prompt=self.system_prompt,
            prompt_mode=self.prompt_mode,
            postprocess_british_spellings=self.postprocess_british_spellings,
            save_reasoning=self.save_reasoning,
            character_cast=self.character_cast,
            messages=copied_messages,
            inference=self.inference,
        )

    def truncate_to_message(self, message_id: str) -> int:
        """Keep messages up to and including `message_id`.

        Returns the number of messages removed after the target.
        """
        for index, message in enumerate[Message](self.messages):
            if message.id != message_id:
                continue
            removed: int = len(self.messages) - (index + 1)
            del self.messages[index + 1 :]
            self.touch()
            return max(removed, 0)
        return 0

    def remove_messages_from(self, message_id: str) -> list[Message]:
        """Remove a message and every later message, preserving prior history."""
        for index, message in enumerate[Message](self.messages):
            if message.id != message_id:
                continue
            removed: list[Message] = self.messages[index:]
            del self.messages[index:]
            self.touch()
            return removed
        return []

    def to_dict(self) -> ChatJSON:
        from .chat_codec import encode_chat

        return encode_chat(self)

    @classmethod
    def from_dict(cls, raw: object) -> Chat:
        from .chat_codec import decode_chat

        return decode_chat(raw)


def generated_chat_title(content: str) -> str:
    """Validate model output and retain the existing title length limit."""

    title = " ".join(content.split())
    while len(title) > 1 and (title[0], title[-1]) in _TITLE_QUOTE_PAIRS:
        title = title[1:-1].strip()
    if not title or any(title in pair for pair in _TITLE_QUOTE_PAIRS):
        raise ValueError("generated chat title cannot be empty")
    if len(title) > CHAT_TITLE_MAX_LENGTH:
        return title[: CHAT_TITLE_MAX_LENGTH - 1].rstrip() + "…"
    return title
