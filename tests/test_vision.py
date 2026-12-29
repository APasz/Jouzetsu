"""Image persistence, history, model compatibility, and protected upload coverage."""

from __future__ import annotations

import base64
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from typing import Literal

import pytest
from image_support import image_bytes
from PIL import ExifTags, Image

from jouzetsu.image_storage import ImageLimits, ImageStorage
from jouzetsu.models import CHAT_SCHEMA_VERSION, Chat, ImageCrop, ImageMediaType, Message


@pytest.fixture()
def image_storage(tmp_path: Path) -> ImageStorage:
    return ImageStorage(tmp_path / "images")


@pytest.mark.parametrize(
    "format,media_type",
    (
        ("PNG", ImageMediaType.PNG),
        ("JPEG", ImageMediaType.JPEG),
        ("WEBP", ImageMediaType.WEBP),
    ),
)
def test_image_storage_preserves_originals_and_decodes_actual_format(
    tmp_path: Path,
    format: Literal["PNG", "JPEG", "WEBP"],
    media_type: ImageMediaType,
) -> None:
    data = image_bytes(format=format)
    storage = ImageStorage(tmp_path)
    image = storage.store(data, "../../picture.wrong-extension")

    assert image.media_type is media_type
    assert image.name == "picture.wrong-extension"
    assert storage.path_for(image).read_bytes() == data
    transport_type = ImageMediaType.PNG if media_type is ImageMediaType.WEBP else media_type
    data_url = storage.data_url(image)
    assert data_url.startswith(f"data:{transport_type.value};base64,")
    with (
        Image.open(BytesIO(base64.b64decode(data_url.split(",", 1)[1]))) as transported,
        Image.open(BytesIO(data)) as original,
    ):
        assert transported.size == original.size
        assert transported.convert("RGBA").tobytes() == original.convert("RGBA").tobytes()
    with Image.open(storage.path_for(image, thumbnail=True)) as preview:
        assert preview.width <= 320 and preview.height <= 240
    assert storage.store(data, image.name) == image
    assert len(list(tmp_path.iterdir())) == 2


def test_source_dimensions_follow_exif_orientation_without_rewriting_the_file(image_storage: ImageStorage) -> None:
    data = BytesIO()
    exif = Image.Exif()
    exif[ExifTags.Base.Orientation] = 6
    Image.new("RGB", (640, 320)).save(data, format="JPEG", exif=exif)
    image = image_storage.store(data.getvalue(), "portrait.jpg")
    assert (image.width, image.height) == (320, 640)
    assert image_storage.read_original(image) == data.getvalue()


def test_crop_uses_oriented_source_pixels_without_embedding_the_original(image_storage: ImageStorage) -> None:
    data = BytesIO()
    exif = Image.Exif()
    exif[ExifTags.Base.Orientation] = 6
    exif[ExifTags.Base.ImageDescription] = "private"
    source = Image.new("RGBA", (640, 320), "red")
    source.paste((20, 40, 60, 128), (500, 10, 580, 70))
    source.save(data, format="PNG", exif=exif)
    image = image_storage.store(data.getvalue(), "portrait.png")
    with Image.open(BytesIO(image_storage.read_source(image, ImageCrop(250, 500, 60, 80)))) as result:
        assert result.format == "PNG" and result.size == (60, 80)
        assert result.getcolors() == [(4800, (20, 40, 60, 128))]
        assert not result.getexif()
    assert image_storage.read_source(image, None) == data.getvalue()
    with pytest.raises(ValueError, match="source dimensions"):
        _ = image_storage.read_source(image, ImageCrop(280, 500, 60, 80))
    with pytest.raises(ValueError, match="reattach"):
        _ = image_storage.read_source(replace(image, width=640, height=320), ImageCrop(0, 0, 60, 80))


def test_crop_respects_image_byte_limit(tmp_path: Path) -> None:
    image = ImageStorage(tmp_path).store(image_bytes(), "source.png")
    limited = ImageStorage(tmp_path, ImageLimits(max_image_bytes=8))
    with pytest.raises(ValueError, match="byte limit"):
        _ = limited.read_source(image, ImageCrop(0, 0, 10, 10))


@pytest.mark.filterwarnings("error:Palette images with Transparency")
def test_palette_transparency_survives_cropping_without_exporting_unused_colours(image_storage: ImageStorage) -> None:
    data = BytesIO()
    source = Image.new("P", (480, 320))
    source.putpalette([255, 0, 0, 0, 0, 255])
    source.paste(1, (300, 120, 400, 220))
    source.save(data, format="PNG", transparency=bytes([0, 128]))
    image = image_storage.store(data.getvalue(), "palette.png")
    assert image_storage.path_for(image, thumbnail=True).is_file()
    with Image.open(BytesIO(image_storage.read_source(image, ImageCrop(300, 120, 100, 100)))) as result:
        assert result.mode == "RGBA" and not result.palette
        assert result.getcolors() == [(10000, (0, 0, 255, 128))]


def test_crop_preserves_16_bit_pixels_and_the_transparency_key(image_storage: ImageStorage) -> None:
    data = BytesIO()
    source = Image.new("I;16", (32, 16), 1000)
    source.paste(Image.new("I;16", (16, 16), 42000), (0, 0))
    source.save(data, format="PNG", transparency=1000)
    image = image_storage.store(data.getvalue(), "depth.png")
    with Image.open(image_storage.available_path(image, thumbnail=True)) as preview:
        assert preview.getpixel((4, 4)) == pytest.approx(42000 >> 8, abs=2)
        assert preview.getpixel((24, 4)) == pytest.approx(1000 >> 8, abs=2)
    with Image.open(BytesIO(image_storage.read_source(image, ImageCrop(15, 3, 2, 1)))) as crop:
        assert crop.getpixel((0, 0)) == 42000
        assert crop.getpixel((1, 0)) == 1000
        assert crop.info["transparency"] == 1000


def test_webp_transport_preserves_transparency(image_storage: ImageStorage) -> None:
    data = BytesIO()
    Image.new("RGBA", (37, 29), (20, 40, 60, 128)).save(data, format="WEBP", lossless=True)
    storage = image_storage
    image = storage.store(data.getvalue(), "transparent.webp")
    data_url = storage.data_url(image)
    assert data_url.startswith("data:image/png;base64,")
    with Image.open(BytesIO(base64.b64decode(data_url.split(",", 1)[1]))) as transported:
        assert transported.size == (37, 29)
        assert transported.convert("RGBA").getpixel((0, 0)) == (20, 40, 60, 128)
    assert storage.path_for(image).read_bytes() == data.getvalue()


@pytest.mark.parametrize("data", (b"not an image", b"<svg></svg>", image_bytes(format="GIF")))
def test_invalid_and_unsupported_images_never_reach_storage(tmp_path: Path, data: bytes) -> None:
    with pytest.raises(ValueError, match="image|JPEG"):
        _ = ImageStorage(tmp_path).store(data, "image.png")
    assert list(tmp_path.iterdir()) == []


def test_corrupt_png_checksum_is_an_image_validation_error(tmp_path: Path) -> None:
    data = bytearray(image_bytes())
    data[data.index(b"IDAT") + 4] ^= 1
    with pytest.raises(ValueError, match="damaged"):
        _ = ImageStorage(tmp_path).store(bytes(data), "broken.png")
    assert not list(tmp_path.iterdir())


def test_truncated_preview_is_rebuilt_from_the_verified_original(image_storage: ImageStorage) -> None:
    image = image_storage.store(image_bytes(), "photo.png")
    preview = image_storage.path_for(image, thumbnail=True)
    expected = preview.read_bytes()
    _ = preview.write_bytes(expected[:-8])
    assert image_storage.available_path(image, thumbnail=True).read_bytes() == expected


def test_image_limits_and_missing_originals_fail_explicitly(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="positive integers"):
        _ = ImageLimits(max_images_per_message=0)
    with pytest.raises(ValueError, match="each image"):
        _ = ImageStorage(tmp_path, ImageLimits(max_image_bytes=2)).store(image_bytes(), "large.png")
    with pytest.raises(ValueError, match="pixel limit"):
        _ = ImageStorage(tmp_path, ImageLimits(max_image_pixels=2)).store(image_bytes(), "large.png")
    storage = ImageStorage(tmp_path)
    image = storage.store(image_bytes(), "original.png")
    _ = storage.path_for(image).write_bytes(b"damaged")
    with pytest.raises(ValueError, match="damaged"):
        _ = storage.data_url(image)
    with pytest.raises(ValueError, match="missing or damaged"):
        storage.validate_available((image,))


def test_reupload_repairs_damaged_originals_and_previews(tmp_path: Path) -> None:
    storage = ImageStorage(tmp_path)
    data = image_bytes()
    image = storage.store(data, "original.png")
    preview_path = storage.path_for(image, thumbnail=True)
    preview_data = preview_path.read_bytes()
    _ = storage.path_for(image).write_bytes(b"x" * len(data))
    _ = preview_path.write_bytes(b"damaged preview")

    assert storage.store(data, image.name) == image
    assert storage.path_for(image).read_bytes() == data
    assert preview_path.read_bytes() == preview_data
    storage.validate_available((image,))


def test_images_round_trip_and_old_chats_load_without_attachments(
    image_storage: ImageStorage,
) -> None:
    image = image_storage.store(image_bytes(), "saved.png")
    chat = Chat(draft_images=(image,), messages=[Message(role="user", images=(image,))])
    assert Chat.from_dict(chat.to_dict()) == chat
    assert chat.to_dict()["schema_version"] == CHAT_SCHEMA_VERSION
    old: dict[str, object] = {
        "schema_version": 1,
        "messages": [{"role": "user", "content": "Old message"}],
    }
    loaded = Chat.from_dict(old)
    assert loaded.draft_images == () and loaded.messages[0].images == ()
    with pytest.raises(ValueError, match="only user"):
        _ = Message(role="assistant", images=(image,))
    with pytest.raises(ValueError, match="SHA-256"):
        _ = replace(image, id="../escape")
