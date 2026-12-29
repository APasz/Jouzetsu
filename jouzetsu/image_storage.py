"""Validated original images and small previews stored by content digest."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import warnings
from collections import Counter
from collections.abc import AsyncGenerator, Awaitable, Buffer, Callable, Generator, Sequence
from contextlib import asynccontextmanager, closing, contextmanager
from dataclasses import dataclass
from enum import Enum, auto
from io import SEEK_END, BytesIO
from pathlib import Path
from typing import Final, override

from PIL import Image, ImageOps

from .async_workers import complete_before_cancelling, run_in_worker
from .atomic_write import DurableWriteGuard, atomic_write_bytes, remove_path
from .models import ImageAttachment, ImageCrop, ImageMediaType, validate_image_source

_IMAGE_FORMATS: Final[dict[str, ImageMediaType]] = {
    "JPEG": ImageMediaType.JPEG,
    "PNG": ImageMediaType.PNG,
    "WEBP": ImageMediaType.WEBP,
}
_PREVIEW_SIZE: Final[tuple[int, int]] = (320, 240)
_JPEG_END: Final = b"\xff\xd9"
_IMAGE_READ_ERRORS: Final = (OSError, SyntaxError, Image.DecompressionBombWarning, Image.DecompressionBombError)
type StoreImage = Callable[[bytes, str], Awaitable[ImageAttachment]]


class ImageCleanup(Enum):
    """Disk outcome of a change that may release one or more attachments."""

    RETAINED = auto()
    DEFERRED = auto()
    DELETED = auto()
    FAILED = auto()


def image_source_key(image: ImageAttachment) -> tuple[str, ImageMediaType, int]:
    """Identify the original and the metadata checked when reading it."""
    return image.id, image.media_type, image.size_bytes


def _write_if_changed(path: Path, data: bytes) -> None:
    """Repair damaged files without rewriting identical shared originals."""

    try:
        if path.read_bytes() == data:
            return
    except FileNotFoundError:
        pass
    atomic_write_bytes(path, data)


def _expand_palette(image: Image.Image) -> Image.Image:
    """Resolve palette colours and transparency keys before discarding metadata."""
    if image.mode == "P" or "transparency" in image.info:
        return image.convert("RGBA" if image.has_transparency_data else "RGB")
    return image


def _preview_pixels(image: Image.Image) -> Image.Image:
    if image.mode == "I;16":
        # Use the high byte in the thumbnail. Direct conversion clips values above 255 to white.
        return Image.frombytes("L", image.size, image.tobytes(), "raw", "L;16")
    return image if image.mode == "RGB" else _expand_palette(image).convert("RGB")


def _preview_available(path: Path) -> bool:
    """Check the header and end marker of our own JPEGs without decoding each gallery tile."""
    try:
        with path.open("rb") as stream, Image.open(stream, formats=("JPEG",)) as preview:
            if preview.width > _PREVIEW_SIZE[0] or preview.height > _PREVIEW_SIZE[1]:
                return False
            stream.seek(-len(_JPEG_END), SEEK_END)
            return stream.read(len(_JPEG_END)) == _JPEG_END
    except _IMAGE_READ_ERRORS:
        return False


class _CropBuffer(BytesIO):
    """Stop the PNG encoder before a large region exceeds the upload budget."""

    def __init__(self, limit: int) -> None:
        super().__init__()
        self._limit = limit

    @override
    def write(self, data: Buffer, /) -> int:
        if self.tell() + memoryview(data).nbytes > self._limit:
            raise ValueError("cropped PNG exceeds the image byte limit")
        return super().write(data)


@dataclass(frozen=True, slots=True)
class ImageLimits:
    """Central upload policy, ready to expose through configuration later."""

    max_image_bytes: int = 64 * 1024 * 1024
    max_batch_bytes: int = 512 * 1024 * 1024
    max_image_pixels: int = 100_000_000
    max_images_per_message: int = 32

    def __post_init__(self) -> None:
        if any(
            type(value) is not int or value < 1
            for value in (
                self.max_image_bytes,
                self.max_batch_bytes,
                self.max_image_pixels,
                self.max_images_per_message,
            )
        ):
            raise ValueError("image limits must be positive integers")

    def validate_image_count(self, count: int) -> None:
        """Apply the same per-message count policy to uploads and merged turns."""

        if count > self.max_images_per_message:
            raise ValueError(f"a message can contain at most {self.max_images_per_message} images")


class ImageStorage:
    """Keep originals shared safely by drafts, messages, forks, and trash."""

    def __init__(self, directory: Path, limits: ImageLimits | None = None) -> None:
        self.directory: Path = directory
        self.limits: ImageLimits = limits or ImageLimits()
        self._write_guard: DurableWriteGuard = DurableWriteGuard()
        self.publication_lock = asyncio.Lock()
        self._in_use: Counter[str] = Counter()
        self._pending_removals: set[str] = set()
        self.on_release: Callable[[Sequence[ImageAttachment]], Awaitable[ImageCleanup]] | None = None

    async def _reserve(self, image: ImageAttachment) -> None:
        async with self.publication_lock:
            self._in_use[image.id] += 1

    async def _release(self, images: Sequence[ImageAttachment], *, discard: bool = False) -> None:
        released: list[ImageAttachment] = []
        for image in images:
            self._in_use[image.id] -= 1
            if discard:
                self._pending_removals.add(image.id)
            if not self._in_use[image.id]:
                del self._in_use[image.id]
                if image.id in self._pending_removals:
                    self._pending_removals.remove(image.id)
                    released.append(image)
        if released and self.on_release is not None:
            _ = await complete_before_cancelling(self.on_release(released))

    def defer_removal_if_busy(self, image_id: str) -> bool:
        """Recheck ownership when the final writer or download releases the image."""
        if image_id not in self._in_use:
            return False
        self._pending_removals.add(image_id)
        return True

    @asynccontextmanager
    async def reading(self, image: ImageAttachment) -> AsyncGenerator[None]:
        """Keep the file available through the response, including a cancelled transfer."""
        await self._reserve(image)
        try:
            yield
        finally:
            await self._release((image,))

    @asynccontextmanager
    async def batch(self) -> AsyncGenerator[StoreImage]:
        """Protect each new file until its draft or generation job owns the batch."""
        staged: list[ImageAttachment] = []

        async def store(data: bytes, name: str) -> ImageAttachment:
            image, preview = await run_in_worker(self._prepare, data, name)
            await self._reserve(image)
            staged.append(image)
            await complete_before_cancelling(run_in_worker(self._publish, image, data, preview))
            return image

        published = False
        try:
            yield store
            published = True
        finally:
            await self._release(staged, discard=not published)

    def store(self, data: bytes, name: str) -> ImageAttachment:
        """Decode and validate an image before publishing its original and preview."""
        image, preview = self._prepare(data, name)
        self._publish(image, data, preview)
        return image

    @contextmanager
    def _open(self, data: bytes) -> Generator[Image.Image]:
        """Apply the storage pixel limit and release decoded pixels before encoding a crop."""
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", Image.DecompressionBombWarning)
                with closing(Image.open(BytesIO(data))) as source:
                    if source.width * source.height > self.limits.max_image_pixels:
                        raise ValueError("image dimensions exceed the pixel limit")
                    yield source
        except _IMAGE_READ_ERRORS as exc:
            raise ValueError("image is invalid, damaged, or too large to decode") from exc

    def _prepare(self, data: bytes, name: str) -> tuple[ImageAttachment, bytes]:
        if not data or len(data) > self.limits.max_image_bytes:
            raise ValueError(f"each image must be between 1 and {self.limits.max_image_bytes:,} bytes")
        with self._open(data) as source:
            media_type = _IMAGE_FORMATS.get(source.format or "")
            if media_type is None:
                raise ValueError("images must be JPEG, PNG, or WebP")
            if getattr(source, "is_animated", False):
                raise ValueError("animated images are not supported")
            source.verify()
        # Pillow requires reopening after verification. Match the orientation used by ComfyUI's LoadImage.
        with self._open(data) as source:
            ImageOps.exif_transpose(source, in_place=True)
            width, height = source.size
            source.thumbnail(_PREVIEW_SIZE)
            preview_data = BytesIO()
            _preview_pixels(source).save(preview_data, format="JPEG", quality=85)

        clean_name: str = Path(name.replace("\\", "/")).name
        clean_name = "".join(character for character in clean_name if character.isprintable()).strip() or "image"
        image = ImageAttachment(
            id=hashlib.sha256(data).hexdigest(),
            name=clean_name,
            media_type=media_type,
            width=width,
            height=height,
            size_bytes=len(data),
        )
        return image, preview_data.getvalue()

    def _publish(self, image: ImageAttachment, data: bytes, preview: bytes) -> None:
        original_path = self.path_for(image)
        preview_path = self.path_for(image, thumbnail=True)
        with self._write_guard.protect(original_path, preview_path):
            _write_if_changed(original_path, data)
            _write_if_changed(preview_path, preview)

    def path_for(self, image: ImageAttachment, *, thumbnail: bool = False) -> Path:
        """Resolve only validated content identifiers, never uploaded path names."""

        suffix: str = "preview.jpg" if thumbnail else image.media_type.value.split("/")[1]
        return self.directory / f"{image.id}.{suffix}"

    def remove(self, image: ImageAttachment) -> None:
        """Unlink an unreferenced original and its rebuildable preview."""
        original = self.path_for(image)
        preview = self.path_for(image, thumbnail=True)
        with self._write_guard.protect(original, preview):
            remove_path(preview)
            remove_path(original)

    def available_path(self, image: ImageAttachment, *, thumbnail: bool = False) -> Path:
        """Repair a missing preview only from its verified original."""
        original = self.path_for(image)
        if not original.is_file():
            raise ValueError(f"original image is missing: {image.name}")
        if not thumbnail:
            return original
        path = self.path_for(image, thumbnail=True)
        if _preview_available(path):
            return path
        _, preview_data = self._prepare(self.read_original(image), image.name)
        # A cancelled request can release its reservation while this worker is decoding.
        with self._write_guard.protect(original, path):
            if not original.is_file():
                raise ValueError(f"original image is missing: {image.name}")
            _write_if_changed(path, preview_data)
        return path

    def validate_available(self, images: Sequence[ImageAttachment]) -> None:
        """Reject missing originals before mutating a transcript for generation."""

        for image in {image_source_key(image): image for image in images}.values():
            _ = self.read_original(image)

    def read_original(self, image: ImageAttachment) -> bytes:
        try:
            data: bytes = self.path_for(image).read_bytes()
        except FileNotFoundError as exc:
            raise ValueError(f"original image is missing or damaged: {image.name}") from exc
        if len(data) != image.size_bytes or hashlib.sha256(data).hexdigest() != image.id:
            raise ValueError(f"original image is missing or damaged: {image.name}")
        return data

    def read_source(self, image: ImageAttachment, crop: ImageCrop | None) -> bytes:
        """Return the original bytes or losslessly encode the selected, oriented pixels."""
        validate_image_source(image, crop)
        if crop is None:
            return self.read_original(image)
        with self._open(self.read_original(image)) as source:
            ImageOps.exif_transpose(source, in_place=True)
            if source.size != (image.width, image.height):
                raise ValueError("source dimensions changed, reattach the image before cropping")
            region = source.crop(crop.box)
        # Palette entries and embedded thumbnails can disclose pixels outside the selection.
        # Expanding 16-bit greyscale into 8-bit RGBA clips values above 255.
        transparency = region.info.pop("transparency", None) if region.mode == "I;16" else None
        region = region.convert("RGB") if region.mode == "CMYK" else _expand_palette(region)
        region.info.clear()
        output = _CropBuffer(self.limits.max_image_bytes)
        region.save(output, format="PNG", transparency=transparency)
        return output.getvalue()

    def data_url(self, image: ImageAttachment) -> str:
        """Encode full-resolution pixels for LM Studio's image content part.

        LM Studio 0.4.26 rejects WebP data URLs on the compatibility endpoint.
        PNG transport preserves decoded WebP pixels and transparency losslessly;
        the uploaded original remains untouched.
        """

        data: bytes = self.read_original(image)
        media_type: ImageMediaType = image.media_type
        if media_type is ImageMediaType.WEBP:
            with self._open(data) as source:
                output = BytesIO()
                ImageOps.exif_transpose(source, in_place=True)
                source.save(output, format="PNG")
                data = output.getvalue()
            media_type = ImageMediaType.PNG
        encoded: str = base64.b64encode(data).decode("ascii")
        return f"data:{media_type.value};base64,{encoded}"
