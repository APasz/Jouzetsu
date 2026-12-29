"""Focused browser coverage for client-side state that unit tests cannot observe."""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import AsyncGenerator, Callable, Iterator
from dataclasses import replace
from pathlib import Path
from queue import SimpleQueue
from threading import Event
from typing import Final, Literal, TypedDict, cast
from unittest.mock import AsyncMock, Mock, PropertyMock, patch
from urllib.parse import parse_qs

import pytest
from browser_support import (
    BrowserServer,
    BrowserTestBackend,
    ResponseGates,
    create_browser_server,
)
from image_support import image_bytes
from playwright.sync_api import (
    Browser,
    CDPSession,
    Error,
    Locator,
    Page,
    Request,
    Route,
    expect,
    sync_playwright,
)

from jouzetsu.backend_codec import backend_fingerprint
from jouzetsu.backend_models import BackendConfig, GenerationAttribution, ModelRef, RegisteredModel, new_backend_id
from jouzetsu.backend_protocol import (
    BackendError,
    BackendErrorCategory,
    GenerationRequest,
    ImageOperation,
    ImagePreview,
    ImageProgress,
    ImageResult,
    ModelDiscovery,
    ModelDownloads,
    PreparedImage,
)
from jouzetsu.comfyui_workflow import Workflow
from jouzetsu.config import (
    CONTINUE_PROMPT_CONTENT,
    ConfigStore,
    DeviceAccessSettings,
    MessageAction,
    MessageActionStyle,
    StarterPrompt,
)
from jouzetsu.huggingface import parse_huggingface_model
from jouzetsu.image_generation import NEGATIVE_KEY, SEED_PARAMETER, SOURCE_PARAMETER, ImageGeneration, WorkflowParameter
from jouzetsu.image_storage import ImageLimits
from jouzetsu.model_downloads import (
    DownloadPhase,
    DownloadProgress,
    GGUFVariant,
    HuggingFaceModel,
    ModelDownloadRequest,
)
from jouzetsu.models import AspectRatio, Chat, ChatTitleSource, ImageAttachment, ImageCrop, ImageDraft, Message
from jouzetsu.runtime import ModelCapabilities, ModelDescriptor
from jouzetsu.web.views.images import workflow_key
from jouzetsu.web.views.model_controls import ModelChoice

_MESSAGE_LIST_SELECTOR: Final[str] = '[data-testid="message-list"]'
_MESSAGE_SELECTOR: Final[str] = "article[data-message-id]"
_SCROLL_RESTORE_TOLERANCE_PX: Final[float] = 2.0
_MANUAL_SCROLL_OFFSET_PX: Final[float] = 17.0
_BROWSER_ACTION_TIMEOUT_MS: Final[float] = 5_000
_LONG_MESSAGE: Final[str] = " ".join(
    "This deliberately long browser-test message keeps the transcript scrollable." for _ in range(20)
)
_STREAMING_RESPONSE: Final[str] = "\n\n".join((_LONG_MESSAGE,) * 3)
pytestmark = pytest.mark.browser


class ScrollMetrics(TypedDict):
    top: float
    maximum: float


class MessagePositionMetrics(TypedDict):
    """Scroll and viewport position of one transcript message."""

    gap: float
    message_top: float
    top: float


class MessageActionLayoutMetrics(TypedDict):
    """Narrow-screen dimensions of a message's action area."""

    actions_width: float
    footer_width: float
    row_count: int


@pytest.fixture()
def chromium_browser() -> Iterator[Browser]:
    """Run Chromium for one test so Playwright releases its event loop afterward."""

    with sync_playwright() as playwright:
        try:
            browser = playwright.chromium.launch()
        except Error as error:
            pytest.skip(
                f"Playwright Chromium is unavailable; run `uv run --group dev playwright install chromium` ({error})"
            )
        try:
            yield browser
        finally:
            browser.close()


@pytest.fixture()
def browser_server(tmp_path: Path) -> Iterator[BrowserServer]:
    """Provide one isolated app process and state store per browser test."""

    server = create_browser_server(tmp_path)
    try:
        yield server
    finally:
        server.close()


@pytest.fixture()
def browser_page(chromium_browser: Browser, browser_server: BrowserServer) -> Iterator[Page]:
    """Create a desktop page whose same-origin requests target the test server."""

    context = chromium_browser.new_context(
        base_url=browser_server.base_url,
        viewport={"width": 960, "height": 720},
        reduced_motion="reduce",
    )
    page = context.new_page()
    page.set_default_timeout(_BROWSER_ACTION_TIMEOUT_MS)
    try:
        yield page
    finally:
        context.close()


@pytest.fixture()
def response_gates(browser_server: BrowserServer) -> Iterator[ResponseGates]:
    """Release paused inference even when a browser assertion fails."""

    gates = ResponseGates()
    browser_server.client.first_token_gate = gates.first_token
    browser_server.client.response_gate = gates.response
    browser_server.client.completion_gate = gates.completion
    try:
        yield gates
    finally:
        for gate in (gates.first_token, gates.response, gates.completion):
            gate.set()


@pytest.fixture()
def touch_browser_page(chromium_browser: Browser, browser_server: BrowserServer) -> Iterator[Page]:
    with chromium_browser.new_context(
        base_url=browser_server.base_url,
        viewport={"width": 390, "height": 844},
        is_mobile=True,
        has_touch=True,
        reduced_motion="reduce",
    ) as context:
        page = context.new_page()
        page.set_default_timeout(_BROWSER_ACTION_TIMEOUT_MS)
        yield page


def _open_new_character(page: Page) -> None:
    page.goto("/characters")
    with page.expect_navigation(wait_until="load"):
        page.get_by_role("button", name="New character").click()
    expect(page.get_by_test_id("character-editor-form")).to_be_visible()
    expect(page.get_by_role("heading", name="Create character")).to_be_visible()


def test_character_presets_add_missing_fields_once_and_keep_local_values(browser_page: Page) -> None:
    page = browser_page
    _open_new_character(page)
    _ = page.get_by_test_id("character-base-preset").select_option(label="Humanoid")
    page.get_by_role("checkbox", name="Visual detail").check()
    apply = page.get_by_test_id("character-apply-presets")
    apply.click()
    expect(page.locator("[data-character-field-label]:focus")).to_have_value("Species")
    species = page.get_by_role("textbox", name="Species value")
    expect(species).to_have_value("Human")
    species.fill("Elf")
    expect(page.get_by_role("textbox", name="Distinguishing features value")).to_be_visible()
    rows = page.locator("[data-character-field]")
    count = rows.count()
    apply.click()
    expect(rows).to_have_count(count)
    expect(species).to_have_value("Elf")


def test_character_onboarding_randomizes_each_name_part(browser_page: Page) -> None:
    """Onboarding keeps both independent randomisers live before a character exists."""

    browser_page.add_init_script("Math.random = () => 0;")
    _open_new_character(browser_page)

    given_name = browser_page.get_by_test_id("character-given-name-input")
    family_name = browser_page.get_by_test_id("character-family-name-input")
    browser_page.get_by_test_id("character-given-name-randomize").click()
    first_given_name = given_name.input_value()
    browser_page.get_by_test_id("character-given-name-randomize").click()
    second_given_name = given_name.input_value()
    browser_page.get_by_test_id("character-family-name-randomize").click()
    first_family_name = family_name.input_value()
    browser_page.get_by_test_id("character-family-name-randomize").click()
    second_family_name = family_name.input_value()

    assert first_given_name
    assert second_given_name
    assert first_given_name != second_given_name
    assert first_family_name
    assert second_family_name
    assert first_family_name != second_family_name
    assert given_name.input_value() == second_given_name


def test_message_scroll_stays_pinned_or_restores_its_position(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    """A full fragment update follows a pinned reader but leaves a browsing reader put."""

    message_id = _seed_scrollable_transcript(browser_server)
    _open_chat_page(browser_page)
    initial = _scroll_metrics(browser_page)
    assert initial["maximum"] > 300

    _set_message_scroll_top(browser_page, initial["maximum"])
    _edit_message_in_background(
        browser_page,
        message_id,
        f"pinned-fragment-update\n\n{_LONG_MESSAGE}\n\n{_LONG_MESSAGE}",
    )
    _wait_for_message_text(browser_page, message_id, "pinned-fragment-update")
    pinned = _scroll_metrics(browser_page)

    assert pinned["maximum"] > initial["maximum"]
    assert pinned["maximum"] - pinned["top"] <= _SCROLL_RESTORE_TOLERANCE_PX

    expected_scroll_top = pinned["maximum"] * 0.35
    _set_message_scroll_top(browser_page, expected_scroll_top)
    _edit_message_in_background(
        browser_page,
        message_id,
        f"restored-fragment-update\n\n{_LONG_MESSAGE}\n\n{_LONG_MESSAGE}\n\n{_LONG_MESSAGE}",
    )
    _wait_for_message_text(browser_page, message_id, "restored-fragment-update")
    restored = _scroll_metrics(browser_page)

    assert abs(restored["top"] - expected_scroll_top) <= _SCROLL_RESTORE_TOLERANCE_PX
    assert restored["maximum"] - restored["top"] > 100


@pytest.mark.parametrize("role", ("user", "assistant"))
def test_saving_a_user_edit_returns_to_the_bottom(
    browser_page: Page, browser_server: BrowserServer, role: Literal["user", "assistant"]
) -> None:
    message = browser_server.state.chats[0].add_message(role, "Original")
    _seed_scrollable_transcript(browser_server)
    _open_chat_page(browser_page)
    browser_page.get_by_test_id(f"edit-message-{message.id}").click()
    expect(browser_page.get_by_test_id("save-edit-button")).to_be_visible()
    browser_page.get_by_test_id("message-input").fill("Revised")
    _set_message_scroll_top(browser_page, 0)
    browser_page.get_by_test_id("save-edit-button").click()
    expect(browser_page.get_by_test_id("send-message-button")).to_be_visible()
    _wait_for_message_text(browser_page, message.id, "Revised")
    _wait_for_animation_frames(browser_page)

    metrics = _scroll_metrics(browser_page)
    expected = metrics["maximum"] if role == "user" else 0
    assert abs(metrics["top"] - expected) <= _SCROLL_RESTORE_TOLERANCE_PX


def _seed_gallery(server: BrowserServer, *, generated: bool) -> int:
    _seed_scrollable_transcript(server)
    images = tuple(
        server.state.images.store(image_bytes(size=size, color=color), f"{color}.png")
        for color, size in (("red", (320, 640)), ("green", (540, 360)), ("blue", (480, 480)))
    )
    chat = server.state.chats[0]
    if generated:
        chat.messages.append(
            Message(
                role="assistant",
                content="A gallery",
                images=images,
                attributions=(GenerationAttribution(ModelRef(new_backend_id(), "Ink"), "Studio", "Ink"),),
            )
        )
    else:
        chat.messages.extend(Message(role="user", content=image.name, images=(image,)) for image in images)
    return len(images)


def _wait_for_loaded_images(page: Page, count: int) -> None:
    page.wait_for_function(
        "count => [...document.querySelectorAll('#message-list img')].filter(img => img.naturalWidth).length === count",
        arg=count,
    )
    _wait_for_animation_frames(page)


@pytest.mark.parametrize("generated", [False, True])
def test_delayed_gallery_images_reserve_space_for_pinned_and_browsing_readers(
    browser_page: Page, browser_server: BrowserServer, generated: bool
) -> None:
    image_count = _seed_gallery(browser_server, generated=generated)
    pending: list[Route] = []
    browser_page.route("**/images/*", lambda route: pending.append(route))
    _open_chat_page(browser_page)
    previous = _scroll_metrics(browser_page)
    assert len(pending) == image_count
    for index, route in enumerate(pending):
        reading_history = index == image_count - 1
        if reading_history:
            _set_message_scroll_top(browser_page, previous["maximum"] / 2)
        route.continue_()
        _wait_for_loaded_images(browser_page, index + 1)
        current = _scroll_metrics(browser_page)
        assert current["maximum"] == previous["maximum"]
        expected = previous["maximum"] / 2 if reading_history else current["maximum"]
        assert abs(current["top"] - expected) <= _SCROLL_RESTORE_TOLERANCE_PX
        previous = current


@pytest.mark.parametrize("move_before_load", [False, True])
def test_reload_restores_a_position_inside_a_late_gallery_unless_the_reader_moves(
    browser_page: Page, browser_server: BrowserServer, move_before_load: bool
) -> None:
    image_count = _seed_gallery(browser_server, generated=True)
    _open_chat_page(browser_page)
    _wait_for_loaded_images(browser_page, image_count)
    expected = _scroll_metrics(browser_page)["maximum"] - 200
    _set_message_scroll_top(browser_page, expected)
    pending: list[Route] = []
    browser_page.route("**/images/*", lambda route: pending.append(route))
    with browser_page.expect_response("**/fragments/chat?*") as response:
        browser_page.reload()
    _ = response.value.body()
    _wait_for_animation_frames(browser_page)
    unloaded = _scroll_metrics(browser_page)
    assert abs(unloaded["top"] - expected) <= _SCROLL_RESTORE_TOLERANCE_PX
    if move_before_load:
        expected = unloaded["maximum"] / 2
        _set_message_scroll_top(browser_page, expected)
    for route in pending:
        route.continue_()
    _wait_for_loaded_images(browser_page, image_count)
    assert abs(_scroll_metrics(browser_page)["top"] - expected) <= _SCROLL_RESTORE_TOLERANCE_PX


def test_message_galleries_share_square_tiles_and_keep_the_prompt_below_the_timestamp(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    _seed_gallery(browser_server, generated=True)
    chat = browser_server.state.chats[0]
    result = chat.messages[-1]
    chat.messages.append(Message(role="user", content="Compare these", images=result.images))
    _expose_event_source(browser_page)
    _open_chat_page(browser_page)
    _wait_for_loaded_images(browser_page, len(result.images) * 2)
    grids = browser_page.locator("#message-list .jouzetsu-image-grid")
    expect(grids).to_have_count(2)
    message = browser_page.locator(_message_selector(result.id))
    prompt = message.locator("details")
    timestamp = message.get_by_test_id(f"message-updated-at-{result.id}")
    expect(timestamp).to_be_visible()
    expect(prompt.locator(".jouzetsu-message-text")).to_be_hidden()
    for width, rows in ((960, 1), (390, 2)):
        browser_page.set_viewport_size({"width": width, "height": 844})
        tiles = grids.locator("img")
        assert tiles.evaluate_all("""images => images.every(img =>
            img.src.endsWith('?thumbnail=1') && getComputedStyle(img).objectFit === 'cover'
            && img.width === img.height && img.width === images[0].width
        )""")
        for gallery in grids.all():
            assert gallery.evaluate("g => g.scrollHeight === g.clientHeight && g.scrollWidth === g.clientWidth")
            assert gallery.locator("img").evaluate_all("imgs => new Set(imgs.map(i => i.offsetTop)).size") == rows
        surface = message.locator(".jouzetsu-message-surface").bounding_box()
        bounds, stamp = prompt.bounding_box(), timestamp.bounding_box()
        assert surface and bounds and stamp
        assert bounds["x"] == surface["x"] and bounds["width"] == surface["width"]
        assert stamp["y"] <= bounds["y"] <= stamp["y"] + stamp["height"]
        label_top = prompt.locator("summary").evaluate("""summary => {
            const label = document.createRange();
            label.selectNodeContents(summary);
            return label.getBoundingClientRect().top;
        }""")
        assert stamp["y"] + stamp["height"] <= label_top
    prompt.locator("summary").click()
    _refresh_chat_from_event(browser_page)
    expect(prompt.locator(".jouzetsu-message-text")).to_be_visible()
    expect(prompt.locator(".jouzetsu-message-text")).to_have_text(result.content)
    expect(timestamp).to_be_visible()


def test_expanding_a_long_prompt_keeps_its_start_visible_and_collapsing_restores_following(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    _seed_gallery(browser_server, generated=True)
    chat = browser_server.state.chats[0]
    chat.messages[-1].content = "First line\n" + _LONG_MESSAGE * 4
    _expose_event_source(browser_page)
    _open_chat_page(browser_page)
    summary = browser_page.locator(".jouzetsu-image-prompt summary")
    summary.click()
    _wait_for_animation_frames(browser_page)
    expect(summary).to_be_in_viewport()
    expanded = _scroll_metrics(browser_page)
    assert expanded["maximum"] - expanded["top"] > _SCROLL_RESTORE_TOLERANCE_PX
    summary.press("Enter")
    _wait_for_animation_frames(browser_page)
    _ = chat.add_message("user", "A later message")
    _refresh_chat_from_event(browser_page)
    metrics = _scroll_metrics(browser_page)
    assert abs(metrics["maximum"] - metrics["top"]) <= _SCROLL_RESTORE_TOLERANCE_PX


def test_fullscreen_viewer_stays_in_one_message_and_downloads_the_selected_original(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    _seed_gallery(browser_server, generated=True)
    chat = browser_server.state.chats[0]
    result = chat.messages[-1]
    upload = Message(role="user", content="", images=result.images[:1])
    chat.messages.append(upload)
    page = browser_page
    _expose_event_source(page)
    _open_chat_page(page)
    tiles = page.locator(_message_selector(result.id)).get_by_role("link")
    tiles.nth(1).press("Enter")
    viewer = page.get_by_role("dialog", name="Image viewer")
    image = viewer.get_by_role("img")
    expect(viewer).to_be_visible()
    assert viewer.evaluate("d => d.clientWidth === innerWidth && d.clientHeight === innerHeight")
    expect(image).to_have_attribute("src", f"{browser_server.base_url}/images/{result.images[1].id}")
    expect(image).to_have_css("object-fit", "contain")
    expect(viewer.get_by_role("status")).to_contain_text("2 / 3")
    viewer.get_by_role("button", name="Zoom in").click()
    fit = viewer.get_by_role("button", name="Fit to screen")
    fit.click()
    page.keyboard.press("+")
    expect(fit).to_be_enabled()
    page.keyboard.press("ArrowRight")
    expect(image).to_have_attribute("alt", "blue.png")
    expect(fit).to_be_disabled()
    viewer.get_by_role("button", name="Next image").click()
    expect(image).to_have_attribute("alt", "red.png")
    page.keyboard.press("ArrowLeft")
    expect(image).to_have_attribute("alt", "blue.png")
    download = viewer.get_by_role("link", name="Download")
    expect(download.locator('svg use[href$="#download"]')).to_be_visible()
    with page.expect_download() as saved:
        download.click()
    assert saved.value.suggested_filename == result.images[-1].name
    assert saved.value.path().read_bytes() == browser_server.state.images.path_for(result.images[-1]).read_bytes()
    page.keyboard.press("Escape")
    expect(viewer).to_be_hidden()
    expect(tiles.nth(1)).to_be_focused()
    page.locator(_message_selector(upload.id)).get_by_role("link").first.click()
    expect(viewer.get_by_role("status")).to_contain_text("1 / 1")
    expect(viewer.get_by_role("button", name="Next image")).to_be_hidden()
    page.keyboard.press("ArrowRight")
    expect(image).to_have_attribute("alt", "red.png")
    upload.images = (replace(upload.images[0], name="Another name.png"),)
    _refresh_chat_from_event(page)
    expect(image).to_have_attribute("alt", upload.images[0].name)
    with page.expect_download() as renamed:
        download.click()
    assert renamed.value.suggested_filename == upload.images[0].name
    upload.images = result.images[1:]
    _refresh_chat_from_event(page)
    expect(viewer).to_be_hidden()


def test_viewer_confirms_and_deletes_only_the_selected_image(
    touch_browser_page: Page, browser_server: BrowserServer
) -> None:
    _seed_gallery(browser_server, generated=True)
    page = touch_browser_page
    state = browser_server.state
    message = state.chats[0].messages[-1]
    first, selected, last = message.images
    _open_chat_page(page)
    tiles = page.locator(_message_selector(message.id)).get_by_role("link")
    tiles.first.tap()
    viewer = page.get_by_role("dialog", name="Image viewer")
    viewer.get_by_role("button", name="Next image").tap()
    remove = viewer.get_by_role("button", name="Delete image")
    page.once("dialog", lambda dialog: dialog.dismiss())
    remove.tap()
    expect(viewer.get_by_role("img")).to_have_attribute("alt", selected.name)
    expect(tiles).to_have_count(3)
    viewer.get_by_role("button", name="Zoom in").tap()
    page.once("dialog", lambda dialog: dialog.accept())
    with page.expect_response("**/images/*/*/delete") as response:
        remove.tap()
    assert response.value.ok
    expect(viewer.get_by_role("img")).to_have_attribute("alt", last.name)
    expect(viewer.locator("[data-viewer-position]")).to_have_text("2 / 2")
    expect(viewer.get_by_role("button", name="Fit to screen")).to_be_disabled()
    expect(viewer.get_by_role("link", name="Download")).to_have_attribute("download", last.name)
    expect(tiles).to_have_count(2)
    assert message.images == (first, last)
    assert not state.images.path_for(selected).exists()
    assert not state.images.path_for(selected, thumbnail=True).exists()
    page.reload()
    expect(tiles).to_have_count(2)
    assert state.storage.load_all()[0].messages[-1].images == message.images


def test_viewer_wraps_after_deleting_the_last_tile_and_closes_when_empty(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    _seed_gallery(browser_server, generated=True)
    page = browser_page
    message = browser_server.state.chats[0].messages[-1]
    first, second, _ = message.images
    _open_chat_page(page)
    page.locator(_message_selector(message.id)).get_by_role("link").last.click()
    viewer = page.get_by_role("dialog", name="Image viewer")
    remove = viewer.get_by_role("button", name="Delete image")
    page.on("dialog", lambda dialog: dialog.accept())
    for remaining, image in ((2, first), (1, second)):
        remove.click()
        expect(viewer.get_by_role("img")).to_have_attribute("alt", image.name)
        expect(viewer.locator("[data-viewer-position]")).to_have_text(f"1 / {remaining}")
    expect(viewer.get_by_role("button", name="Next image")).to_be_hidden()
    remove.click()
    expect(viewer).to_be_hidden()
    assert not message.images


def test_deleting_the_first_of_two_identical_images_resets_zoom_for_the_next_copy(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    page = browser_page
    image = browser_server.state.images.store(image_bytes(), "copy.png")
    message = browser_server.state.chats[0].add_message("user", "Two copies")
    message.images = (image, image)
    _open_chat_page(page)
    tile = page.locator(_message_selector(message.id)).get_by_role("link").first
    tile.click()
    viewer = page.get_by_role("dialog", name="Image viewer")
    viewer.get_by_role("button", name="Zoom in").click()
    page.once("dialog", lambda dialog: dialog.accept())
    viewer.get_by_role("button", name="Delete image").click()
    expect(viewer.locator("[data-viewer-position]")).to_have_text("1 / 1")
    expect(viewer.get_by_role("button", name="Fit to screen")).to_be_disabled()
    expect(viewer.get_by_role("link", name="Download")).to_be_visible()
    expect(viewer.get_by_text("The shared file is still in use.", exact=False)).to_be_visible()
    page.keyboard.press("Escape")
    expect(tile).to_be_focused()


@pytest.mark.parametrize("same_message", [True, False])
@pytest.mark.parametrize("accepted", [True, False])
def test_late_delete_response_does_not_close_or_report_errors_in_a_reopened_viewer(
    browser_page: Page, browser_server: BrowserServer, accepted: bool, same_message: bool
) -> None:
    _seed_gallery(browser_server, generated=same_message)
    page = browser_page
    _open_chat_page(page)
    tiles = page.locator(".jouzetsu-image-grid a")
    viewer = page.get_by_role("dialog", name="Image viewer")
    pending: list[Route] = []
    page.route("**/images/*/*/delete", lambda route: pending.append(route))
    tiles.nth(0).click()
    page.once("dialog", lambda dialog: dialog.accept())
    with page.expect_request("**/images/*/*/delete"):
        viewer.get_by_role("button", name="Delete image").click()
    page.keyboard.press("Escape")
    tiles.nth(1).click()
    expect(viewer.get_by_role("img")).to_have_attribute("alt", "green.png")
    viewer.get_by_role("button", name="Zoom in").click()
    if accepted:
        pending[0].continue_()
    else:
        pending[0].fulfill(status=409, body="Outdated image")
    page.wait_for_function("() => !document.querySelector('#image-viewer form[aria-busy]')")
    expect(viewer.get_by_role("img")).to_have_attribute("alt", "green.png")
    expect(viewer.get_by_role("button", name="Fit to screen")).to_be_enabled()
    if same_message and accepted:
        expect(viewer.locator("[data-viewer-position]")).to_have_text("1 / 2")
    expect(viewer.get_by_role("alert")).to_have_count(0)
    expect(viewer.get_by_role("button", name="Delete image")).to_be_enabled()


def _viewer_centre(image: Locator) -> tuple[float, float]:
    bounds = image.bounding_box()
    assert bounds
    return bounds["x"] + bounds["width"] / 2, bounds["y"] + bounds["height"] / 2


def test_viewer_keeps_zoom_and_returns_focus_after_a_caption_refresh(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    _seed_gallery(browser_server, generated=False)
    message = browser_server.state.chats[0].messages[-1]
    page = browser_page
    _expose_event_source(page)
    _open_chat_page(page)
    tile = page.locator(_message_selector(message.id)).get_by_role("img")
    tile.click()
    viewer = page.get_by_role("dialog", name="Image viewer")
    image = viewer.get_by_role("img")
    expect(image).to_be_visible()
    x, y = _viewer_centre(image)
    page.mouse.move(x, y)
    page.mouse.wheel(0, -1)
    fit = viewer.get_by_role("button", name="Fit to screen")
    expect(fit).to_be_enabled()
    assert image.evaluate("img => img.getBoundingClientRect().width < img.clientWidth * 1.1")
    fit.click()
    page.mouse.click(x, y)
    page.mouse.down()
    page.mouse.move(x * 1.5, y)
    page.mouse.move(x, y)
    page.mouse.up()
    expect(fit).to_have_text("2×")
    message.content = "Updated caption"
    _refresh_chat_from_event(page)
    expect(fit).to_have_text("2×")
    page.keyboard.press("Escape")
    expect(page.locator(_message_selector(message.id)).get_by_role("link").first).to_be_focused()


def test_touch_viewer_swipes_when_fitted_and_pans_when_zoomed(
    touch_browser_page: Page, browser_server: BrowserServer
) -> None:
    _seed_gallery(browser_server, generated=True)
    page = touch_browser_page
    _open_chat_page(page)
    page.locator("#message-list .jouzetsu-image-grid img").first.tap()
    viewer = page.get_by_role("dialog", name="Image viewer")
    image = viewer.get_by_role("img")
    x, y = _viewer_centre(image)
    session = page.context.new_cdp_session(page)

    def swipe() -> None:
        _dispatch_touch(session, "touchStart", x * 1.5, y)
        _dispatch_touch(session, "touchMove", x * 0.5, y)
        _dispatch_touch(session, "touchEnd")

    swipe()
    expect(image).to_have_attribute("alt", "green.png")
    page.touchscreen.tap(x, y)
    before = image.bounding_box()
    swipe()
    after = image.bounding_box()
    assert before and after and after["x"] < before["x"]
    expect(image).to_have_attribute("alt", "green.png")
    viewer.get_by_role("button", name="Close").tap()
    expect(viewer).to_be_hidden()


def _expose_event_source(page: Page) -> None:
    """Allow a test to issue a refresh at a known point in a mutation."""

    page.add_init_script("""(() => {
        const EventSourceConstructor = window.EventSource;
        window.EventSource = class extends EventSourceConstructor {
            constructor(...args) { super(...args); window.testEventSource = this; }
        };
    })();""")


def _hold_next_response(page: Page, path: str) -> None:
    """Pause delivery of a completed request while allowing later requests through."""
    page.evaluate(
        """path => {
            const original = window.fetch.bind(window);
            window.fetch = async (url, options) => {
                if (new URL(url, location.href).pathname !== path) return original(url, options);
                window.fetch = original;
                const response = await original(url, options);
                // Drain the body so Playwright can observe completion while the page is paused.
                await response.clone().arrayBuffer();
                await new Promise(resolve => { window.releaseResponse = resolve; });
                return response;
            };
        }""",
        path,
    )


def _refresh_chat_from_event(page: Page, kind: Literal["full", "stream"] = "full") -> None:
    path = "/fragments/chat/live" if kind == "stream" else "/fragments/chat"
    with page.expect_response(f"**{path}?*") as refreshed:
        page.evaluate(
            """kind => window.testEventSource.dispatchEvent(
                new MessageEvent('state', {data: JSON.stringify({kind})}),
            )""",
            kind,
        )
    assert refreshed.value.ok
    _ = refreshed.value.body()
    _wait_for_animation_frames(page)


@pytest.mark.parametrize(("send_only", "scroll_during_refresh"), [(False, False), (True, False), (False, True)])
@pytest.mark.usefixtures("response_gates")
def test_live_refresh_overtaking_a_send_respects_the_latest_scroll(
    browser_page: Page, browser_server: BrowserServer, send_only: bool, scroll_during_refresh: bool
) -> None:
    _seed_scrollable_transcript(browser_server)
    _expose_event_source(browser_page)
    _open_chat_page(browser_page)
    browser_page.evaluate("window.testEventSource.close()")
    _set_message_scroll_top(browser_page, 0)
    browser_page.get_by_test_id("message-input").fill("New turn")
    pending: list[Route] = []
    browser_page.route("**/fragments/chat?*", lambda route: pending.append(route), times=1)
    with browser_page.expect_request("**/fragments/chat?*"):
        if send_only:
            _send_only(browser_page)
        else:
            browser_page.get_by_test_id("send-message-button").click()
    reading = _scroll_metrics(browser_page)["maximum"] / 2
    if scroll_during_refresh:
        _set_message_scroll_top(browser_page, reading)
    _refresh_chat_from_event(browser_page)
    expect(browser_page.get_by_test_id("message-list")).to_contain_text("New turn")
    with browser_page.expect_response("**/fragments/chat?*"):
        pending[0].continue_()
    _wait_for_animation_frames(browser_page)
    metrics = _scroll_metrics(browser_page)
    expected = reading if scroll_during_refresh else metrics["maximum"]
    assert abs(metrics["top"] - expected) <= _SCROLL_RESTORE_TOLERANCE_PX


def _pause_message_removals(page: Page) -> None:
    """Expose live refreshes and hold removal animations for deterministic interaction checks."""

    _expose_event_source(page)
    page.add_init_script("""(() => {
        const animate = Element.prototype.animate;
        Element.prototype.animate = function (...args) {
            const animation = animate.apply(this, args);
            if (this.matches('.jouzetsu-message.is-removing')) animation.pause();
            return animation;
        };
    })();""")


@pytest.mark.parametrize("viewport_width", [960, 390])
@pytest.mark.parametrize("last_message", [False, True])
def test_message_deletion_fades_then_collapses_after_confirmation(
    browser_page: Page, browser_server: BrowserServer, viewport_width: int, last_message: bool
) -> None:
    browser_page.set_viewport_size({"width": viewport_width, "height": 720})
    browser_page.emulate_media(reduced_motion="no-preference")
    _pause_message_removals(browser_page)
    chat = browser_server.state.chats[0]
    if not last_message:
        _ = chat.add_message("user", "Keep the first message")
    deleted = chat.add_message("assistant", "Delete this message")
    if not last_message:
        _ = chat.add_message("user", "Keep the following message")
    retained_ids = [message.id for message in chat.messages if message.id != deleted.id]
    _open_chat_page(browser_page)
    message = browser_page.locator(_message_selector(deleted.id))
    original_height = message.evaluate("element => element.offsetHeight")
    browser_page.evaluate("""() => {
        const fetch = window.fetch.bind(window);
        window.fetch = async (url, options) => {
            if (new URL(url, location.href).pathname.endsWith('/delete')) {
                await new Promise(resolve => { window.releaseDeletion = resolve; });
            }
            return fetch(url, options);
        };
    }""")
    browser_page.get_by_test_id(f"delete-message-{deleted.id}").click()
    browser_page.wait_for_function("() => typeof window.releaseDeletion === 'function'")
    expect(message).not_to_have_class(re.compile(r"\bis-removing\b"))
    assert chat.find_message(deleted.id) is not None
    expect(browser_page.locator("#notice-area")).not_to_contain_text("Message deleted")

    browser_page.evaluate("window.releaseDeletion()")
    expect(message).to_have_class(re.compile(r"\bis-removing\b"))
    expect(message).to_have_attribute("inert", "")
    expect(message).to_have_attribute("aria-hidden", "true")
    assert chat.find_message(deleted.id) is None
    _refresh_chat_from_event(browser_page)
    assert message.evaluate("element => element.getAnimations().length") == 1

    message.evaluate("""element => {
        const animation = element.getAnimations()[0];
        animation.currentTime = Number(animation.effect.getTiming().duration) * 0.25;
    }""")
    opacity = float(message.evaluate("element => getComputedStyle(element).opacity"))
    assert 0 < opacity < 1
    assert abs(message.evaluate("element => element.offsetHeight") - original_height) <= 1
    assert message.evaluate("element => getComputedStyle(element).transform") != "matrix(1, 0, 0, 1, 0, 0)"

    message.evaluate("""element => {
        const animation = element.getAnimations()[0];
        animation.currentTime = Number(animation.effect.getTiming().duration) * 0.8;
    }""")
    expect(message).to_have_css("opacity", "0")
    assert 0 < message.evaluate("element => element.offsetHeight") < original_height
    message.evaluate("element => element.getAnimations()[0].finish()")
    expect(message).to_have_count(0)
    expect(browser_page.locator(".is-removing")).to_have_count(0)
    expect(browser_page.locator("#notice-area [role=status]")).to_have_text("Message deleted")
    assert (
        browser_page.locator(_MESSAGE_SELECTOR).evaluate_all(
            "elements => elements.map(element => element.dataset.messageId)"
        )
        == retained_ids
    )
    if last_message:
        expect(browser_page.get_by_test_id("empty-chat-message")).to_be_visible()
    expect(browser_page.get_by_test_id("message-input")).to_be_focused()
    browser_page.reload()
    expect(message).to_have_count(0)


def test_message_deletion_does_not_delay_follow_up_actions(browser_page: Page, browser_server: BrowserServer) -> None:
    browser_page.emulate_media(reduced_motion="no-preference")
    _pause_message_removals(browser_page)
    chat = browser_server.state.chats[0]
    _ = chat.add_message("user", "Keep the question")
    deleted = chat.add_message("assistant", "Remove this answer")
    _open_chat_page(browser_page)
    browser_page.get_by_test_id(f"delete-message-{deleted.id}").click()
    removing = browser_page.locator(_message_selector(deleted.id))
    expect(removing).to_have_class(re.compile(r"\bis-removing\b"))
    expect(browser_page.locator("#chat-fragment")).to_have_attribute("data-revision", str(chat.revision))
    browser_page.get_by_test_id("message-input").fill("Send while the deletion animation is running")
    _send_only(browser_page)
    expect(browser_page.get_by_test_id("message-input")).to_have_value("")
    expect(browser_page.locator(_MESSAGE_SELECTOR).last).to_contain_text("Send while the deletion animation is running")
    expect(removing).to_have_class(re.compile(r"\bis-removing\b"))
    assert chat.messages[-1].content == "Send while the deletion animation is running"
    removing.evaluate("element => element.getAnimations()[0].finish()")
    expect(removing).to_have_count(0)


def test_removing_the_last_message_keeps_continue_gestures_available(
    touch_browser_page: Page, browser_server: BrowserServer
) -> None:
    page = touch_browser_page
    page.emulate_media(reduced_motion="no-preference")
    _pause_message_removals(page)
    chat = browser_server.state.chats[0]
    _ = chat.add_message("user", "Keep the question")
    retained = chat.add_message("assistant", "Continue this answer")
    deleted = chat.add_message("user", "Delete the last message")
    _open_chat_page(page)
    page.get_by_test_id(f"delete-message-{deleted.id}").click()
    removing = page.locator(_message_selector(deleted.id))
    expect(removing).to_have_class(re.compile(r"\bis-removing\b"))
    page.locator(f"{_message_selector(retained.id)} .jouzetsu-message-text").evaluate("""element => {
        for (let swipe = 0; swipe < 2; swipe += 1) {
            const start = new Touch({identifier: swipe, target: element, clientX: 100, clientY: 200});
            const end = new Touch({identifier: swipe, target: element, clientX: 100, clientY: 140});
            element.dispatchEvent(new TouchEvent('touchstart', {bubbles: true, touches: [start]}));
            element.dispatchEvent(new TouchEvent('touchend', {bubbles: true, changedTouches: [end]}));
        }
    }""")
    expect(page.get_by_text("Browser test reply", exact=True)).to_be_visible()
    assert len(browser_server.client.requests) == 1
    removing.evaluate("element => element.getAnimations()[0].finish()")
    expect(removing).to_have_count(0)


def test_deletion_preserves_the_empty_state_alongside_an_error(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    browser_page.emulate_media(reduced_motion="no-preference")
    _pause_message_removals(browser_page)
    chat = browser_server.state.chats[0]
    deleted = chat.add_message("user", "Delete the final message")
    browser_server.state.session(chat.id).reject(BackendError(BackendErrorCategory.OFFLINE, "Backend offline"))
    _open_chat_page(browser_page)
    expect(browser_page.locator("[data-composer-status-detail]")).to_have_text("Backend offline")
    browser_page.get_by_test_id(f"delete-message-{deleted.id}").click()
    removing = browser_page.locator(_message_selector(deleted.id))
    expect(removing).to_have_class(re.compile(r"\bis-removing\b"))
    expect(browser_page.get_by_test_id("empty-chat-message")).to_be_hidden()
    expect(browser_page.locator('[data-message-id="generation-error"]')).to_contain_text("Backend offline")
    removing.evaluate("element => element.getAnimations()[0].cancel()")
    expect(removing).to_have_count(0)
    expect(browser_page.get_by_test_id("empty-chat-message")).to_be_visible()
    expect(browser_page.locator('[data-message-id="generation-error"]')).to_contain_text("Backend offline")


def test_deletion_works_without_the_animation_api(browser_page: Page, browser_server: BrowserServer) -> None:
    browser_page.emulate_media(reduced_motion="no-preference")
    deleted = browser_server.state.chats[0].add_message("user", "Delete without animation support")
    _open_chat_page(browser_page)
    browser_page.evaluate("Element.prototype.animate = undefined")
    browser_page.get_by_test_id(f"delete-message-{deleted.id}").click()
    expect(browser_page.locator(_message_selector(deleted.id))).to_have_count(0)
    expect(browser_page.get_by_test_id("empty-chat-message")).to_be_visible()
    expect(browser_page.locator("#notice-area [role=status]")).to_have_text("Message deleted")


def test_message_deletion_respects_reduced_motion(browser_page: Page, browser_server: BrowserServer) -> None:
    message = browser_server.state.chats[0].add_message("user", "Delete without motion")
    _open_chat_page(browser_page)
    browser_page.evaluate("""() => {
        window.removalAnimationCount = 0;
        const animate = Element.prototype.animate;
        Element.prototype.animate = function (...args) {
            if (this.matches('.jouzetsu-message')) window.removalAnimationCount += 1;
            return animate.apply(this, args);
        };
    }""")
    browser_page.get_by_test_id(f"delete-message-{message.id}").click()
    expect(browser_page.locator(_message_selector(message.id))).to_have_count(0)
    expect(browser_page.get_by_test_id("empty-chat-message")).to_be_visible()
    expect(browser_page.locator("#notice-area [role=status]")).to_have_text("Message deleted")
    assert browser_page.evaluate("window.removalAnimationCount") == 0


def test_failed_message_deletion_keeps_the_message_visible(browser_page: Page, browser_server: BrowserServer) -> None:
    browser_page.emulate_media(reduced_motion="no-preference")
    chat = browser_server.state.chats[0]
    message = chat.add_message("user", "Keep this message after rejection")
    _open_chat_page(browser_page)
    browser_page.route(
        f"**/messages/{message.id}/delete",
        lambda route: route.fulfill(status=409, body="Controlled rejected deletion"),
    )
    browser_page.get_by_test_id(f"delete-message-{message.id}").click()
    expect(browser_page.locator("#notice-area [role=alert]")).to_have_text("Controlled rejected deletion")
    rendered = browser_page.locator(_message_selector(message.id))
    expect(rendered).to_be_visible()
    expect(rendered).not_to_have_class(re.compile(r"\bis-removing\b"))
    expect(rendered).to_have_css("opacity", "1")
    assert chat.find_message(message.id) is message
    assert rendered.evaluate("element => element.getAnimations().length") == 0


@pytest.mark.parametrize("pinned", [False, True])
def test_message_deletion_preserves_the_readers_scroll_position(
    browser_page: Page, browser_server: BrowserServer, pinned: bool
) -> None:
    browser_page.emulate_media(reduced_motion="no-preference")
    last_id = _seed_scrollable_transcript(browser_server)
    _open_chat_page(browser_page)
    maximum = _scroll_metrics(browser_page)["maximum"]
    expected_top = maximum if pinned else maximum * 0.35
    _set_message_scroll_top(browser_page, expected_top)
    deleted_id = last_id if pinned else browser_server.state.chats[0].messages[0].id
    browser_page.get_by_test_id(f"delete-message-{deleted_id}").evaluate("element => element.click()")
    expect(browser_page.locator(_message_selector(deleted_id))).to_have_count(0)
    expect(browser_page.locator("#notice-area [role=status]")).to_have_text("Message deleted")
    _wait_for_animation_frames(browser_page)
    metrics = _scroll_metrics(browser_page)
    assert metrics["maximum"] < maximum
    if pinned:
        assert metrics["maximum"] - metrics["top"] <= _SCROLL_RESTORE_TOLERANCE_PX
    else:
        assert abs(metrics["top"] - expected_top) <= _SCROLL_RESTORE_TOLERANCE_PX


def test_narrow_message_actions_use_the_full_footer_width_before_wrapping(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    """Five mobile controls stay on one row in a 280px-wide message list."""

    browser_page.set_viewport_size({"width": 640, "height": 720})
    chat = browser_server.state.chats[0]
    _ = chat.add_message("user", "Prompt")
    _ = chat.add_message("assistant", "Earlier reply")
    message = chat.add_message("assistant", '"Certainly."')
    _open_chat_page(browser_page)
    _constrain_message_list_width(browser_page, 280)

    selector = _message_selector(message.id)
    assert browser_page.locator(f"{selector} .jouzetsu-message-action").count() == 5
    layout = _message_action_layout_metrics(browser_page, selector)

    assert layout["footer_width"] <= 250
    assert abs(layout["actions_width"] - layout["footer_width"]) <= _SCROLL_RESTORE_TOLERANCE_PX
    assert layout["row_count"] == 1


def test_new_messages_snap_to_bottom_then_stream_to_top_on_narrow_viewport(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    """A mobile turn settles at the tail before its streamed reply follows to the top."""

    browser_page.set_viewport_size({"width": 390, "height": 720})
    _seed_transcript(browser_server, 6, _LONG_MESSAGE)
    completion_gate = _configure_paused_streaming_response(browser_server)
    try:
        _open_chat_page(browser_page)
        browser_page.get_by_test_id("message-input").fill("Generate a long reply")
        browser_page.get_by_test_id("send-message-button").click()
        browser_page.wait_for_selector("article.is-streaming[data-message-id]")
        _wait_for_animation_frames(browser_page)

        browser_page.wait_for_function(
            "() => document.querySelector('article.is-streaming[data-message-id]')"
            "?.innerText.includes('deliberately long')",
        )
        _wait_for_animation_frames(browser_page)
        assistant_turn = _message_position_metrics(browser_page, "article.is-streaming[data-message-id]")
        assert abs(assistant_turn["message_top"]) <= _SCROLL_RESTORE_TOLERANCE_PX
        assert assistant_turn["gap"] > _MANUAL_SCROLL_OFFSET_PX

        manual_scroll_top = assistant_turn["top"] + _MANUAL_SCROLL_OFFSET_PX
        _set_message_scroll_top(browser_page, manual_scroll_top)
        manual_position = _message_position_metrics(browser_page, "article.is-streaming[data-message-id]")
        assert abs(manual_position["top"] - manual_scroll_top) <= _SCROLL_RESTORE_TOLERANCE_PX
        completion_gate.set()
        browser_page.wait_for_function("() => !document.querySelector('article.is-streaming[data-message-id]')")
        _wait_for_animation_frames(browser_page)
        completed = _message_position_metrics(browser_page, "article.is-assistant[data-message-id]:last-child")

        assert abs(completed["message_top"] - manual_position["message_top"]) <= _SCROLL_RESTORE_TOLERANCE_PX
    finally:
        completion_gate.set()


@pytest.mark.parametrize("follow_tail", [False, True])
def test_regenerated_reply_keeps_the_readers_position_through_completion(
    browser_page: Page, browser_server: BrowserServer, response_gates: ResponseGates, follow_tail: bool
) -> None:
    original_id = _seed_scrollable_transcript(browser_server)
    browser_server.client.response_content = _STREAMING_RESPONSE
    _open_chat_page(browser_page)
    browser_page.get_by_test_id(f"regenerate-message-{original_id}").click()
    expect(browser_page.locator("article.is-regenerating")).to_be_visible()
    response_gates.first_token.set()
    response_gates.response.set()
    expect(browser_page.locator("article.is-streaming")).to_contain_text("deliberately long")
    _wait_for_animation_frames(browser_page)
    streaming = _message_position_metrics(browser_page, "article.is-streaming")
    assert abs(streaming["message_top"]) <= _SCROLL_RESTORE_TOLERANCE_PX
    assert streaming["gap"] > _MANUAL_SCROLL_OFFSET_PX
    if follow_tail:
        _set_message_scroll_top(browser_page, streaming["top"] + streaming["gap"])
    _append_reply_chunk(browser_server, _LONG_MESSAGE)
    response_gates.completion.set()
    expect(browser_page.locator("article.is-streaming")).to_have_count(0)
    _wait_for_animation_frames(browser_page)
    completed = _message_position_metrics(browser_page, _message_selector(original_id))
    assert abs(completed["gap"] if follow_tail else completed["message_top"]) <= _SCROLL_RESTORE_TOLERANCE_PX


def _append_reply_chunk(server: BrowserServer, content: str) -> None:
    """Publish another chunk while the browser test backend is paused at its completion gate."""
    job = server.state.inference.job(server.state.chats[0].id)
    assert job is not None
    job.text_fragments.append(f"\n{content}")
    job.publish_preview(job.text)


def test_scrolling_to_the_bottom_follows_the_stream_until_scrolling_up(
    browser_page: Page, browser_server: BrowserServer, response_gates: ResponseGates
) -> None:
    _seed_scrollable_transcript(browser_server)
    browser_server.client.response_content = _STREAMING_RESPONSE
    _expose_event_source(browser_page)
    _open_chat_page(browser_page)
    browser_page.get_by_test_id("message-input").fill("Keep writing")
    browser_page.get_by_test_id("send-message-button").click()
    expect(browser_page.locator("[data-streaming-pending]")).to_be_visible()
    # Finish the send refresh before issuing events that can coalesce with it.
    _refresh_chat_from_event(browser_page)
    response_gates.first_token.set()
    response_gates.response.set()
    expect(browser_page.locator("article.is-streaming")).to_contain_text("deliberately long")
    _wait_for_animation_frames(browser_page)
    initial = _scroll_metrics(browser_page)
    assert initial["maximum"] > initial["top"] + _MANUAL_SCROLL_OFFSET_PX
    browser_page.locator("article.is-streaming p").first.evaluate("p => getSelection().selectAllChildren(p)")
    _refresh_chat_from_event(browser_page, "stream")
    assert "deliberately long" in browser_page.evaluate("getSelection().toString()")

    _set_message_scroll_top(browser_page, initial["maximum"])
    _append_reply_chunk(browser_server, _LONG_MESSAGE)
    _refresh_chat_from_event(browser_page, "stream")
    followed = _scroll_metrics(browser_page)
    assert followed["maximum"] > initial["maximum"]
    assert followed["maximum"] - followed["top"] <= _SCROLL_RESTORE_TOLERANCE_PX

    reading = followed["top"] - _MANUAL_SCROLL_OFFSET_PX
    _set_message_scroll_top(browser_page, reading)
    _append_reply_chunk(browser_server, _LONG_MESSAGE)
    _refresh_chat_from_event(browser_page, "stream")
    assert abs(_scroll_metrics(browser_page)["top"] - reading) <= _SCROLL_RESTORE_TOLERANCE_PX
    response_gates.completion.set()
    expect(browser_page.locator("article.is-streaming")).to_have_count(0)
    _wait_for_animation_frames(browser_page)
    assert abs(_scroll_metrics(browser_page)["top"] - reading) <= _SCROLL_RESTORE_TOLERANCE_PX


@pytest.mark.parametrize("continuation", (False, True))
def test_regenerate_button_replaces_its_reply_using_only_the_previous_history(
    browser_page: Page,
    browser_server: BrowserServer,
    continuation: bool,
) -> None:
    state = browser_server.state
    chat: Chat = state.chats[0]
    _ = chat.add_message("user", "First question")
    earlier_reply = chat.add_message("assistant", "Keep this earlier answer")
    _ = chat.add_message("user", "Latest question")
    if continuation:
        _ = chat.add_message("assistant", "Keep this response before continuing")
    history: list[tuple[str, str]] = [(message.role, message.content) for message in chat.messages]
    previous_ids: list[str] = [message.id for message in chat.messages]
    target = chat.add_message("assistant", "Replace this reply")
    browser_server.client.response_content = "Regenerated answer"
    _open_chat_page(browser_page)
    expect(browser_page.get_by_test_id(f"regenerate-message-{earlier_reply.id}")).to_have_count(0)
    browser_page.get_by_test_id("message-input").fill("Keep this unsent draft")
    browser_page.get_by_test_id(f"regenerate-message-{target.id}").click()

    expect(browser_page.get_by_text("Regenerated answer", exact=True)).to_be_visible()
    expect(browser_page.locator(_message_selector(target.id))).to_have_count(1)
    expect(browser_page.locator(_MESSAGE_SELECTOR)).to_have_count(len(previous_ids) + 1)
    expect(browser_page.get_by_test_id("message-input")).to_have_value("Keep this unsent draft")
    requests = browser_server.client.requests
    assert len(requests) == 1
    expected_history: list[tuple[str, str]] = [
        ("system", state.config.generation.system_prompt),
        *history,
    ]
    if continuation:
        expected_history.append(("user", CONTINUE_PROMPT_CONTENT))
    assert [(message.role, message.content) for message in requests[0].messages] == expected_history
    assert [message.id for message in chat.messages[:-1]] == previous_ids
    assert chat.messages[-1].id == target.id
    assert chat.messages[-1].content == "Regenerated answer"
    assert chat.draft == "Keep this unsent draft"


@pytest.mark.parametrize("dark_mode", [False, True])
def test_message_frames_stay_neutral_and_active_glows_follow_the_rail(
    browser_page: Page, browser_server: BrowserServer, dark_mode: bool
) -> None:
    browser_server.state.config.ui.dark_mode = dark_mode
    _seed_transcript(browser_server, 1, "Message frame sample")
    _open_chat_page(browser_page)
    neutral = _rendered_css_colour(browser_page, "--jouzetsu-app-border")

    for width, rail_width in ((640, 2), (641, 3)):
        browser_page.set_viewport_size({"width": width, "height": 844})
        for role, rail_side, states in (
            ("user", "right", ("is-editing",)),
            ("assistant", "left", ("is-editing", "is-streaming", "is-regenerating")),
        ):
            message = browser_page.locator(f".jouzetsu-message.is-{role}")
            surface = message.locator(".jouzetsu-message-surface")
            accent = _rendered_css_colour(browser_page, f"--jouzetsu-{role}-accent")
            for state in ("", *states):
                message.evaluate(
                    """(element, state) => {
                        element.classList.remove('is-editing', 'is-streaming', 'is-regenerating');
                        if (state) element.classList.add(state);
                    }""",
                    state,
                )
                for side in ("top", "right", "bottom", "left"):
                    is_rail = side == rail_side
                    expect(surface).to_have_css(f"border-{side}-color", accent if is_rail else neutral)
                    expect(surface).to_have_css(f"border-{side}-width", f"{rail_width if is_rail else 1}px")
                if state:
                    shadow_offset = -rail_width if role == "user" else rail_width
                    expect(surface).to_have_css("box-shadow", re.compile(rf" {shadow_offset}px 0px 0px 0px inset"))
                if state in ("is-streaming", "is-regenerating"):
                    assert (
                        surface.evaluate("element => getComputedStyle(element, '::before').width") == f"{rail_width}px"
                    )
                    assert (
                        surface.evaluate("element => getComputedStyle(element, '::before').left") == f"{-rail_width}px"
                    )


@pytest.mark.parametrize("reduced_motion", [False, True])
@pytest.mark.parametrize("stop_before_text", [False, True])
def test_regeneration_rail_reverses_while_waiting_then_streams_normally(
    browser_page: Page,
    browser_server: BrowserServer,
    response_gates: ResponseGates,
    reduced_motion: bool,
    stop_before_text: bool,
) -> None:
    browser_page.emulate_media(reduced_motion="reduce" if reduced_motion else "no-preference")
    chat = browser_server.state.chats[0]
    _ = chat.add_message("user", "Give me an answer")
    original = chat.add_message("assistant", "The current answer stays visible.")
    original_content = original.content
    browser_server.client.response_reasoning = "Considering a different answer"
    browser_server.client.response_content = "A new answer is streaming."
    animation_name = "none" if reduced_motion else "jouzetsu-streaming-rail-scan"
    _open_chat_page(browser_page)
    browser_page.get_by_test_id(f"regenerate-message-{original.id}").click()
    message = browser_page.locator(_message_selector(original.id))
    expect(message).to_have_class(re.compile(r"\bis-regenerating\b"))
    expect(message).to_contain_text(original_content)
    expect(browser_page.locator("[data-streaming-pending]")).to_have_count(0)
    rail = message.locator(".jouzetsu-message-surface")
    assert rail.evaluate("element => getComputedStyle(element, '::before').animationName") == animation_name
    if not reduced_motion:
        assert rail.evaluate("element => getComputedStyle(element, '::before').animationDirection") == "alternate"

    response_gates.first_token.set()
    expect(browser_page.get_by_test_id("generation-reasoning")).to_be_visible()
    expect(message).to_have_class(re.compile(r"\bis-regenerating\b"))
    expect(message).to_contain_text(original_content)

    if stop_before_text:
        browser_page.get_by_test_id("stop-generation-button").click()
        expect(message).not_to_have_class(re.compile(r"\bis-regenerating\b"))
        expect(message).to_contain_text(original_content)
        assert original.content == original_content
    else:
        response_gates.response.set()
        streaming = browser_page.locator("article.is-streaming")
        expect(streaming).to_contain_text("A new answer is streaming.")
        expect(browser_page.locator("article.is-regenerating")).to_have_count(0)
        expect(browser_page.get_by_text(original_content, exact=True)).to_have_count(0)
        rail = streaming.locator(".jouzetsu-message-surface")
        assert rail.evaluate("element => getComputedStyle(element, '::before').animationName") == animation_name
        assert rail.evaluate("element => getComputedStyle(element, '::before').animationDirection") == "normal"
        response_gates.completion.set()
        expect(streaming).to_have_count(0)
        expect(message).to_contain_text("A new answer is streaming.")

    assert len(chat.messages) == 2
    browser_page.reload()
    expect(browser_page.locator("article.is-regenerating, article.is-streaming")).to_have_count(0)
    expect(message).to_contain_text(original_content if stop_before_text else "A new answer is streaming.")


def test_continue_streams_a_new_message_and_preserves_the_original_on_reload(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    chat = browser_server.state.chats[0]
    _ = chat.add_message("user", "Tell me a story")
    original = chat.add_message("assistant", "An unfinished story")
    original_record = original.to_dict()
    gate = Event()
    browser_server.client.completion_gate = gate
    browser_server.client.response_content = "The next part"
    try:
        _open_chat_page(browser_page)
        browser_page.get_by_test_id(f"continue-message-{original.id}").click()
        expect(browser_page.locator("article.is-streaming")).to_contain_text("The next part")
        expect(browser_page.locator(_MESSAGE_SELECTOR)).to_have_count(3)
        expect(browser_page.locator(_message_selector(original.id))).to_contain_text("An unfinished story")
        assert original.to_dict() == original_record
        assert len(chat.messages) == 2
        gate.set()
        browser_page.wait_for_function("() => !document.querySelector('article.is-streaming')")
        assert len(chat.messages) == 3
        assert chat.messages[-2] is original
        assert chat.messages[-1].id != original.id
        assert chat.messages[-1].content == "The next part"
        assert original.to_dict() == original_record
        browser_page.reload()
        expect(browser_page.locator(_MESSAGE_SELECTOR)).to_have_count(3)
        expect(browser_page.get_by_text("An unfinished story", exact=True)).to_be_visible()
        expect(browser_page.get_by_text("The next part", exact=True)).to_be_visible()
    finally:
        gate.set()


def _use_vision_inventory(monkeypatch: pytest.MonkeyPatch) -> None:
    async def inventory(
        _client: BrowserTestBackend,
    ) -> tuple[ModelDescriptor, ...]:
        return (
            ModelDescriptor(
                key="browser-test-model",
                display_name="Vision model",
                capabilities=ModelCapabilities(vision=True),
            ),
            ModelDescriptor(key="text-model", display_name="Text model"),
        )

    _ = (monkeypatch, inventory)


def _open_vision_chat(page: Page) -> None:
    page.goto("/chats")


def test_mobile_keyboard_paste_attaches_an_unnamed_image_without_disturbing_the_draft(
    touch_browser_page: Page, browser_server: BrowserServer
) -> None:
    page = touch_browser_page
    page.add_init_script("Object.defineProperty(navigator, 'clipboard', {value: undefined})")
    _open_chat_page(page)
    field = page.get_by_test_id("message-input")
    expect(field).to_have_css("-webkit-user-modify", "read-write")
    caption = "Desribe this\nimage"
    field.fill(caption)
    data = image_bytes(format="JPEG")
    assert field.evaluate(
        """(field, bytes) => {
            field.setSelectionRange(3, 3);
            const clipboardData = new DataTransfer();
            clipboardData.items.add(new File([new Uint8Array(bytes)], '', {type: 'image/jpeg'}));
            const paste = new ClipboardEvent('paste', {bubbles: true, cancelable: true, clipboardData});
            return !field.dispatchEvent(paste);
        }""",
        list(data),
    )
    expect(page.get_by_test_id("remove-draft-image")).to_have_accessible_name("Remove image.jpeg")
    expect(field).to_be_focused()
    expect(field).to_have_value(caption)
    expect(field).to_have_js_property("selectionStart", 3)
    page.keyboard.insert_text("c")
    _send_only(page)
    expect(page.locator(_MESSAGE_SELECTOR)).to_have_count(1)
    message = browser_server.state.chats[0].messages[0]
    assert message.content == "Describe this\nimage"
    (attached,) = message.images
    assert browser_server.state.images.path_for(attached).read_bytes() == data


def test_uploads_keep_send_disabled_through_fragment_refreshes(
    browser_page: Page,
    browser_server: BrowserServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_vision_inventory(monkeypatch)
    _open_vision_chat(browser_page)
    browser_page.get_by_test_id("message-input").fill("Describe the image")
    browser_page.evaluate(
        """() => {
            const fetch = window.fetch.bind(window);
            window.fetch = async (url, options) => {
                if (new URL(url, location.href).pathname.endsWith('/images')) {
                    await new Promise((resolve) => { window.releaseImageUpload = resolve; });
                }
                return fetch(url, options);
            };
        }"""
    )
    browser_page.get_by_test_id("image-upload-input").set_input_files(
        {"name": "red.png", "mimeType": "image/png", "buffer": image_bytes()}
    )
    expect(browser_page.get_by_test_id("send-message-button")).to_be_disabled()
    expect(browser_page.locator("[data-image-upload-pending]")).to_be_visible()
    browser_page.get_by_test_id("open-settings-button").click()
    with browser_page.expect_response("**/fragments/chat*"):
        browser_page.locator("#settings-panel [data-model-picker-value]").evaluate(
            "control => control.dispatchEvent(new Event('change', { bubbles: true }))"
        )
    browser_page.get_by_role("button", name="Close settings").click()
    expect(browser_page.get_by_test_id("send-message-button")).to_be_disabled()
    expect(browser_page.locator("[data-image-upload-pending]")).to_be_visible()
    browser_page.evaluate("window.releaseImageUpload()")
    expect(browser_page.get_by_test_id("remove-draft-image")).to_have_count(1)
    expect(browser_page.get_by_test_id("send-message-button")).to_be_enabled()
    expect(browser_page.locator("[data-image-upload-pending]")).to_be_hidden()
    browser_page.get_by_test_id("send-message-button").click()
    expect(browser_page.get_by_text("Browser test reply", exact=True)).to_be_visible()
    request = browser_server.client.requests[0]
    assert request.messages[-1].content == "Describe the image"
    assert len(request.messages[-1].images) == 1


@pytest.mark.parametrize("first_upload_succeeds", (True, False))
def test_image_queue_waits_for_added_uploads_and_retains_batch_failures(
    browser_page: Page, first_upload_succeeds: bool
) -> None:
    _open_chat_page(browser_page)
    result = browser_page.evaluate(
        """async (firstUploadSucceeds) => {
            const { ImageController } = await import('/static/app/images.js');
            const releases = [];
            const waiters = [];
            const nextRelease = () => releases.length ? Promise.resolve(releases.shift()) : new Promise((resolve) => waiters.push(resolve));
            const originalFetch = window.fetch.bind(window);
            window.fetch = (url, options) => new URL(url, location.href).pathname.endsWith('/images')
                ? new Promise((resolve) => { const waiter = waiters.shift(); if (waiter) waiter(resolve); else releases.push(resolve); })
                : originalFetch(url, options);
            const images = new ImageController({ announce: () => {}, syncPrimary: () => {}, drafts: {flush: async () => true, serialize: async (operation) => operation(), savedRevision: () => {}} });
            const form = document.createElement('form');
            form.dataset.imageUploadForm = 'true';
            form.action = document.querySelector('[data-image-upload-form]').action;
            images.handleSubmit(form, null);
            let settled = false;
            const flushed = images.flush().then((success) => { settled = true; return success; });
            images.handleSubmit(form, null);
            (await nextRelease())(new Response(JSON.stringify({draft_revision: 1}), { status: firstUploadSucceeds ? 200 : 400 }));
            const secondRelease = await nextRelease();
            const waitedForBoth = !settled && images.isUploading;
            const latestFlush = images.flush();
            secondRelease(new Response(JSON.stringify({draft_revision: 2})));
            const succeeded = await flushed;
            const batchSucceeded = await latestFlush;
            images.handleSubmit(form, null);
            (await nextRelease())(new Response(JSON.stringify({draft_revision: 2})));
            return { waitedForBoth, succeeded, batchSucceeded, recovered: await images.flush() };
        }""",
        first_upload_succeeds,
    )
    assert result == {
        "waitedForBoth": True,
        "succeeded": first_upload_succeeds,
        "batchSucceeded": first_upload_succeeds,
        "recovered": True,
    }


def test_cancel_edit_returns_to_the_chat_and_preserves_the_unsent_draft(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    chat = browser_server.state.chats[0]
    message = chat.add_message("user", "Original message")
    _ = chat.add_message("assistant", "Original reply")
    _open_chat_page(browser_page)
    field = browser_page.get_by_test_id("message-input")
    expect(field).to_have_js_property("spellcheck", False)
    field.fill("Unsent draft")
    browser_page.get_by_test_id(f"edit-message-{message.id}").click()
    expect(browser_page.get_by_role("textbox", name="Edit message", exact=True)).to_have_value("Original message")
    expect(field).to_have_js_property("spellcheck", False)
    field.fill("Discard this edit")
    browser_page.get_by_test_id("cancel-edit-button").click()
    expect(browser_page).to_have_url(f"{browser_server.base_url}/chats/{chat.id}")
    expect(field).to_have_value("Unsent draft")
    browser_page.reload()
    expect(field).to_have_value("Unsent draft")
    assert message.content == "Original message"


@pytest.mark.parametrize("viewport_width", (960, 390))
def test_spelling_settings_collapse_without_losing_values_or_hiding_errors(
    browser_page: Page, browser_server: BrowserServer, viewport_width: int
) -> None:
    browser_page.set_viewport_size({"width": viewport_width, "height": 844})
    original_replacements = list(browser_server.state.config.generation.british_spelling_replacements)
    _open_utility_page(browser_page, "/settings")
    details = browser_page.get_by_test_id("spelling-replacements-details")
    expect(details).to_have_js_property("open", False)
    save = browser_page.get_by_test_id("save-global-generation-button")
    expect(save).to_be_visible()
    browser_page.wait_for_function("""() => {
        const button = document.querySelector('[data-testid="save-global-generation-button"]');
        if (!button) return false;
        const bounds = button.getBoundingClientRect();
        return bounds.width > 0 && bounds.height > 0 && bounds.bottom <= window.innerHeight;
    }""")
    with browser_page.expect_navigation(wait_until="load"):
        save.click()
    assert browser_server.state.config.generation.british_spelling_replacements == original_replacements
    details.locator("summary").click()
    source = details.locator("[data-spelling-source]").first
    source.fill("two words")
    details.locator("summary").click()
    save.click()
    expect(details).to_have_js_property("open", True)
    expect(source).to_be_focused()
    expect(details.locator("[data-spelling-validation]")).to_contain_text("single-word")


def test_message_context_menu_copies_and_forks_at_the_selected_message(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    """The shared context menu applies actions to its selected transcript message."""

    _ = browser_server.state.chats[0].add_message("user", "Fork source")
    selected = browser_server.state.chats[0].add_message("assistant", "Copy this selected reply")
    _ = browser_server.state.chats[0].add_message("user", "Excluded after fork")
    browser_page.add_init_script(
        """
        Object.defineProperty(navigator, 'clipboard', {
            configurable: true,
            value: {
                writeText: async (text) => { window.__browserTestClipboard = text; },
            },
        });
        """
    )
    _open_chat_page(browser_page)

    selected_message = browser_page.locator(_message_selector(selected.id))
    selected_message.click(button="right")
    menu = browser_page.get_by_test_id("message-context-menu")
    expect(menu).to_be_visible()
    expect(browser_page.get_by_test_id("message-fork-context-action")).to_have_attribute(
        "action", f"/messages/{selected.id}/fork"
    )

    browser_page.get_by_test_id("message-copy-context-action").click()
    browser_page.wait_for_function("() => window.__browserTestClipboard === 'Copy this selected reply'")
    expect(menu).not_to_be_visible()

    previous_chat_id = browser_page.locator("#chat-fragment").get_attribute("data-chat-id")
    assert previous_chat_id is not None
    selected_message.click(button="right")
    fork_action = browser_page.get_by_test_id("message-fork-context-action")
    expect(menu).to_be_visible()
    expect(fork_action).to_be_visible()
    fork_action.get_by_role("menuitem", name="Fork chat").click()
    browser_page.wait_for_function(
        """(oldChatId) => document.querySelector('#chat-fragment')?.dataset.chatId !== oldChatId""",
        arg=previous_chat_id,
    )

    expect(browser_page.locator(_MESSAGE_SELECTOR)).to_have_count(2)
    expect(browser_page.get_by_text("Fork source", exact=True)).to_be_visible()
    expect(browser_page.get_by_text("Copy this selected reply", exact=True)).to_be_visible()
    expect(browser_page.get_by_text("Excluded after fork")).to_have_count(0)


@pytest.mark.parametrize("viewport_width", [390, 960])
@pytest.mark.parametrize("stop_before_text", [False, True])
def test_pending_reply_dots_cover_prompt_processing_and_reasoning(
    browser_page: Page,
    browser_server: BrowserServer,
    response_gates: ResponseGates,
    viewport_width: int,
    stop_before_text: bool,
) -> None:
    browser_page.set_viewport_size({"width": viewport_width, "height": 844})
    browser_server.client.response_reasoning = "Working through the question"
    _open_chat_page(browser_page)
    browser_page.get_by_test_id("message-input").fill("Take your time")
    browser_page.get_by_test_id("send-message-button").click()
    pending = browser_page.locator('[data-streaming-pending="true"]')
    reply = browser_page.locator("article.is-streaming")
    expect(pending).to_be_visible()
    expect(pending.locator(".jouzetsu-streaming-pending-dot")).to_have_count(3)
    reply_id = reply.get_attribute("data-message-id")
    assert reply_id is not None
    chat = browser_server.state.chats[0]
    assert [message.role for message in chat.messages] == ["user"]

    browser_page.reload()
    expect(pending).to_be_visible()
    expect(reply).to_have_attribute("data-message-id", reply_id)
    response_gates.first_token.set()
    expect(browser_page.get_by_test_id("generation-reasoning")).to_be_visible()
    expect(pending).to_be_visible()

    if stop_before_text:
        browser_page.get_by_test_id("stop-generation-button").click()
        expect(reply).to_have_count(0)
        expect(browser_page.locator("article.is-assistant")).to_have_count(0)
        assert [message.role for message in chat.messages] == ["user"]
    else:
        response_gates.response.set()
        expect(reply).to_contain_text("Browser test reply")
        expect(pending).to_have_count(0)
        expect(reply).to_have_attribute("data-message-id", reply_id)
        response_gates.completion.set()
        expect(reply).to_have_count(0)
        expect(browser_page.locator(_message_selector(reply_id))).to_contain_text("Browser test reply")
        assert chat.messages[-1].id == reply_id

    browser_page.reload()
    expect(pending).to_have_count(0)
    expect(browser_page.locator("article.is-assistant")).to_have_count(0 if stop_before_text else 1)


@pytest.mark.parametrize("regenerating", [False, True])
def test_waiting_reasoning_updates_do_not_refresh_the_transcript(
    browser_page: Page, browser_server: BrowserServer, response_gates: ResponseGates, regenerating: bool
) -> None:
    browser_server.client.response_reasoning = "A reasoning update while the reply is pending"
    chat = browser_server.state.chats[0]
    if regenerating:
        _ = chat.add_message("user", "An earlier question")
        _ = chat.add_message("assistant", "The answer being regenerated")
    full_refreshes: list[str] = []
    _open_chat_page(browser_page)
    if regenerating:
        browser_page.get_by_test_id(f"regenerate-message-{chat.messages[-1].id}").click()
    else:
        browser_page.get_by_test_id("message-input").fill("A new question")
        browser_page.get_by_test_id("send-message-button").click()
    active = browser_page.locator("article.is-streaming, article.is-regenerating")
    expect(active).to_be_visible()
    browser_page.wait_for_function("() => !document.querySelector('[data-chat-mutation-saving=\"true\"]')")
    browser_page.reload()
    # An outstanding refresh from the previous document can also match a page-level response listener.
    browser_page.wait_for_function(
        "() => performance.getEntriesByType('resource').some(entry => new URL(entry.name).pathname === '/fragments/chat')"
    )
    _wait_for_animation_frames(browser_page)

    def record_full_refresh(request: Request) -> None:
        if "/fragments/chat?" in request.url or "/fragments/chat/composer?" in request.url:
            full_refreshes.append(request.url)

    browser_page.on("request", record_full_refresh)
    response_gates.first_token.set()
    expect(browser_page.get_by_test_id("generation-reasoning").locator("pre")).to_have_text(
        browser_server.client.response_reasoning
    )
    assert not full_refreshes


@pytest.mark.parametrize("viewport_width", [390, 960])
@pytest.mark.parametrize("resized", [False, True])
def test_thinking_disclosure_stays_open_through_reasoning_and_draft_refreshes(
    browser_page: Page,
    browser_server: BrowserServer,
    viewport_width: int,
    resized: bool,
) -> None:
    browser_page.set_viewport_size({"width": viewport_width, "height": 844})
    gate = Event()
    initial_reasoning = "\n".join(f"Reasoning step {index}" for index in range(20))
    browser_server.client.response_reasoning = initial_reasoning
    browser_server.client.response_content = ""
    browser_server.client.completion_gate = gate
    try:
        _open_chat_page(browser_page)
        browser_page.get_by_test_id("message-input").fill("Think about this")
        browser_page.get_by_test_id("send-message-button").click()
        reasoning = browser_page.get_by_test_id("generation-reasoning")
        expect(reasoning).to_be_visible()
        if resized:
            browser_page.get_by_test_id("composer-resize-handle").press("ArrowUp")
        reasoning.locator("summary").click()
        expect(reasoning).to_have_js_property("open", True)
        expect(reasoning.locator("pre")).to_have_text(initial_reasoning)
        expect(reasoning.locator("pre")).to_be_visible()
        _wait_for_animation_frames(browser_page)
        reasoning_bounds = reasoning.bounding_box()
        input_bounds = browser_page.get_by_test_id("message-input").bounding_box()
        assert reasoning_bounds and input_bounds
        assert reasoning_bounds["y"] + reasoning_bounds["height"] <= input_bounds["y"] + 1
        _ = reasoning.evaluate("element => { window.reasoningElement = element; }")
        browser_page.get_by_test_id("message-input").fill("My next message")
        browser_page.wait_for_function(
            "() => document.querySelector('.jouzetsu-composer-form input[name=draft_revision]').value === '2'"
        )
        expect(reasoning).to_have_js_property("open", True)
        assert browser_page.evaluate("window.reasoningElement === document.getElementById('generation-reasoning')")
        chat_id = browser_server.state.chats[0].id
        job = browser_server.state.inference.job(chat_id)
        assert job is not None
        job.reasoning_fragments[:] = ["A later reasoning step"]
        job.publish_preview(job.preview.content)
        _create_chat_in_background(browser_page)
        expect(reasoning.locator("pre")).to_have_text("A later reasoning step")
        expect(reasoning).to_have_js_property("open", True)
        assert browser_page.evaluate("window.reasoningElement === document.getElementById('generation-reasoning')")
        reasoning.locator("summary").click()
        expect(reasoning).to_have_js_property("open", False)
    finally:
        gate.set()


@pytest.mark.parametrize("last_chunk_at_completion", [False, True])
def test_stream_resumes_following_after_thinking_closes(
    browser_page: Page, browser_server: BrowserServer, response_gates: ResponseGates, last_chunk_at_completion: bool
) -> None:
    """The partial reply fits only with Thinking closed. More text should bring it back to the top."""

    _seed_scrollable_transcript(browser_server)
    browser_server.client.response_reasoning = _LONG_MESSAGE
    browser_server.client.response_content = "\n".join(f"Line {index}" for index in range(20))
    _expose_event_source(browser_page)
    _open_chat_page(browser_page)
    browser_page.get_by_test_id("message-input").fill("A long answer please")
    browser_page.get_by_test_id("send-message-button").click()
    response_gates.first_token.set()
    summary = browser_page.get_by_test_id("generation-reasoning").locator("summary")
    summary.click()
    _wait_for_animation_frames(browser_page)
    response_gates.response.set()
    reply = "article.is-streaming"
    expect(browser_page.locator(reply)).to_contain_text("Line 19")
    _wait_for_animation_frames(browser_page)
    assert abs(_message_position_metrics(browser_page, reply)["message_top"]) <= _SCROLL_RESTORE_TOLERANCE_PX

    summary.click()
    _wait_for_animation_frames(browser_page)
    assert _message_position_metrics(browser_page, reply)["message_top"] > _MANUAL_SCROLL_OFFSET_PX
    _append_reply_chunk(browser_server, _STREAMING_RESPONSE)
    if not last_chunk_at_completion:
        _refresh_chat_from_event(browser_page, "stream")
        expect(browser_page.locator(reply)).to_contain_text("deliberately long")
        assert abs(_message_position_metrics(browser_page, reply)["message_top"]) <= _SCROLL_RESTORE_TOLERANCE_PX

    response_gates.completion.set()
    expect(browser_page.locator(reply)).to_have_count(0)
    expect(browser_page.locator("article.is-assistant:last-child")).to_contain_text("deliberately long")
    _wait_for_animation_frames(browser_page)
    completed = _message_position_metrics(browser_page, "article.is-assistant:last-child")
    assert abs(completed["message_top"]) <= _SCROLL_RESTORE_TOLERANCE_PX


@pytest.mark.parametrize("stop_generation", [False, True])
def test_thinking_disclosure_resets_when_generation_ends(
    browser_page: Page, browser_server: BrowserServer, stop_generation: bool
) -> None:
    completion_gate, next_completion_gate = Event(), Event()
    browser_server.client.response_reasoning = "Reasoning for the first reply"
    browser_server.client.completion_gate = completion_gate
    try:
        _open_chat_page(browser_page)
        browser_page.get_by_test_id("message-input").fill("Think about this")
        browser_page.get_by_test_id("send-message-button").click()
        reasoning = browser_page.get_by_test_id("generation-reasoning")
        expect(reasoning).to_be_visible()
        reasoning.locator("summary").click()
        expect(reasoning).to_have_js_property("open", True)

        if stop_generation:
            browser_page.get_by_test_id("stop-generation-button").click()
        else:
            completion_gate.set()

        expect(browser_page.get_by_test_id("send-message-button")).to_be_visible()
        expect(reasoning).to_be_hidden()
        expect(reasoning).to_have_js_property("open", False)

        browser_server.client.response_reasoning = "Reasoning for the next reply"
        browser_server.client.completion_gate = next_completion_gate
        browser_page.get_by_test_id("message-input").fill("Think again")
        browser_page.get_by_test_id("send-message-button").click()
        expect(reasoning).to_be_visible()
        expect(reasoning.locator("pre")).to_have_text("Reasoning for the next reply")
        expect(reasoning).to_have_js_property("open", False)
        reasoning.locator("summary").click()
        expect(reasoning).to_have_js_property("open", True)
    finally:
        completion_gate.set()
        next_completion_gate.set()


def _dispatch_touch(
    session: CDPSession,
    phase: Literal["touchStart", "touchMove", "touchEnd", "touchCancel"],
    x: float = 0,
    y: float = 0,
) -> None:
    send = cast(Callable[[str, dict[str, object]], object], session.send)
    _ = send(
        "Input.dispatchTouchEvent",
        {
            "type": phase,
            "touchPoints": [{"x": x, "y": y}] if phase in {"touchStart", "touchMove"} else [],
        },
    )


def test_mobile_long_press_opens_message_menu_and_details(
    touch_browser_page: Page, browser_server: BrowserServer
) -> None:
    message = browser_server.state.chats[0].add_message("assistant", "Touch this reply")
    message.set_reasoning("Saved reasoning")
    page = touch_browser_page
    _open_chat_page(page)
    page.clock.install()
    session = page.context.new_cdp_session(page)
    bounds = page.locator(_message_selector(message.id) + " .jouzetsu-message-text").bounding_box()
    assert bounds
    _dispatch_touch(session, "touchStart", bounds["x"] + 20, bounds["y"] + 10)
    page.clock.run_for(600)
    _dispatch_touch(session, "touchEnd")
    menu = page.get_by_test_id("message-context-menu")
    expect(menu).to_be_visible()
    page.get_by_role("menuitem", name="Message details", exact=True).tap()
    expect(page.get_by_test_id("message-details-reasoning")).to_have_text("Saved reasoning")


@pytest.mark.parametrize("gesture", ["tap", "move", "cancel"])
def test_mobile_message_long_press_cancels_without_blocking_the_next_hold(
    touch_browser_page: Page,
    browser_server: BrowserServer,
    gesture: Literal["tap", "move", "cancel"],
) -> None:
    message = browser_server.state.chats[0].add_message("user", "Touch this prompt")
    page = touch_browser_page
    _open_chat_page(page)
    page.clock.install()
    session = page.context.new_cdp_session(page)
    bounds = page.locator(_message_selector(message.id) + " .jouzetsu-message-text").bounding_box()
    assert bounds
    x, y = bounds["x"] + 20, bounds["y"] + 10
    _dispatch_touch(session, "touchStart", x, y)
    if gesture == "move":
        _dispatch_touch(session, "touchMove", x, y + 30)
        page.clock.run_for(600)
    _dispatch_touch(session, "touchCancel" if gesture == "cancel" else "touchEnd")
    page.clock.run_for(600)
    menu = page.get_by_test_id("message-context-menu")
    expect(menu).not_to_be_visible()
    _dispatch_touch(session, "touchStart", x, y)
    page.clock.run_for(600)
    _dispatch_touch(session, "touchEnd")
    expect(menu).to_be_visible()
    assert not browser_server.client.requests


def test_fragment_replacement_reconciles_unchanged_messages(browser_page: Page, browser_server: BrowserServer) -> None:
    """A full update keeps the transcript container and unchanged message nodes intact."""

    edited = browser_server.state.chats[0].add_message("user", "Original message")
    stable = browser_server.state.chats[0].add_message("assistant", "Stable reply")
    _open_chat_page(browser_page)
    retained = browser_page.evaluate(
        """(stableId) => {
            const messageList = document.getElementById('message-list');
            const stableMessage = Array.from(
                document.querySelectorAll('article[data-message-id]'),
            ).find((message) => message.dataset.messageId === stableId);
            window.__browserTestMessageList = messageList;
            window.__browserTestStableMessage = stableMessage;
            window.stableTime = stableMessage.querySelector('[data-message-updated-at]').firstChild;
            return Boolean(messageList && stableMessage);
        }""",
        stable.id,
    )
    assert retained is True

    _edit_message_in_background(browser_page, edited.id, "Edited through a fragment")
    _wait_for_message_text(browser_page, edited.id, "Edited through a fragment")

    identities_retained: object = browser_page.evaluate(
        """(stableId) => {
            const stableMessage = Array.from(
                document.querySelectorAll('article[data-message-id]'),
            ).find((message) => message.dataset.messageId === stableId);
            return {
                messageList: document.getElementById('message-list') === window.__browserTestMessageList,
                stableMessage: stableMessage === window.__browserTestStableMessage,
                timestamp: stableMessage.querySelector('[data-message-updated-at]').firstChild === window.stableTime,
            };
        }""",
        stable.id,
    )
    assert identities_retained == {"messageList": True, "stableMessage": True, "timestamp": True}
    action = browser_page.get_by_test_id(f"delete-message-{stable.id}").locator("..")
    expect(action.locator('input[name="revision"]')).to_have_value(str(browser_server.state.chats[0].revision))


def _open_chat_page(page: Page) -> None:
    """Open the browser workspace after its live refresh connection is established."""

    with page.expect_response(
        lambda response: response.url.split("?", maxsplit=1)[0].endswith("/fragments/chat")
    ) as initial_fragment:
        page.goto("/chats")
    assert initial_fragment.value.ok
    _ = initial_fragment.value.body()
    expect(page.get_by_test_id("message-list")).to_be_visible()
    _wait_for_animation_frames(page)


def _open_homepage_utility(page: Page, marker: str) -> None:
    with page.expect_navigation(wait_until="load"):
        page.get_by_test_id(marker).click()


def _open_utility_page(page: Page, path: str) -> None:
    page.goto(path)
    expect(page.locator("[data-utility-page]")).to_be_visible()
    page.wait_for_load_state("load")


def _refresh_utility_in_background(page: Page) -> None:
    """Publish a configuration change and wait for this utility to reconcile."""

    page.evaluate("window.originalUtility = document.querySelector('[data-utility-page]')")
    token = page.locator("[data-csrf-token]").get_attribute("data-csrf-token")
    assert token
    response = page.request.post(
        "/settings/global/prompt", headers={"X-Jouzetsu-CSRF": token}, form={"system_prompt": "Background refresh"}
    )
    assert response.ok
    page.wait_for_function("() => document.querySelector('[data-utility-page]') !== window.originalUtility")


def _send_only(page: Page) -> None:
    page.get_by_test_id("composer-menu-toggle").click()
    page.get_by_test_id("send-only-button").click()


@pytest.mark.parametrize("viewport_width", [960, 390])
def test_colourway_editor_updates_owned_ui_and_light_mode(
    browser_page: Page,
    browser_server: BrowserServer,
    tmp_path: Path,
    viewport_width: int,
) -> None:
    """Saving four main colours updates real CSS without coupling role accents."""

    browser_page.set_viewport_size({"width": viewport_width, "height": 844})
    _ = browser_server.state.chats[0].add_message("user", "My message")
    _ = browser_server.state.chats[0].add_message("assistant", "Assistant reply")
    chat_page = browser_page.context.new_page()
    _open_chat_page(chat_page)
    _open_utility_page(browser_page, "/settings")
    browser_page.get_by_test_id("global-settings-appearance-tab").click()

    for owner, value in (
        ("app", "#897aab"),
        ("user", "#ff6600"),
        ("assistant", "#00aa88"),
        ("system", "#4488ee"),
    ):
        browser_page.get_by_test_id(f"theme-{owner}-accent-color").fill(value)

    def save() -> None:
        with browser_page.expect_navigation(wait_until="load"):
            browser_page.get_by_test_id("save-global-appearance-button").click()
        browser_page.mouse.move(0, 0)
        expect(browser_page.get_by_test_id("theme-app-colourway")).to_be_visible()

    save()
    expected = {
        "app": "rgb(137, 122, 171)",
        "user": "rgb(255, 102, 0)",
        "assistant": "rgb(0, 170, 136)",
        "system": "rgb(68, 136, 238)",
    }
    assert _rendered_colourways(browser_page, chat_page) == expected
    expect(chat_page.locator(".jouzetsu-composer-primary")).to_have_css("background-color", expected["user"])

    browser_page.get_by_test_id("theme-user-accent-color").fill("#22bbdd")
    save()
    expected["user"] = "rgb(34, 187, 221)"
    assert _rendered_colourways(browser_page, chat_page) == expected
    expect(chat_page.locator(".jouzetsu-composer-primary")).to_have_css("background-color", expected["user"])

    browser_page.get_by_test_id("appearance-dark-mode").uncheck()
    save()
    assert _rendered_colourways(browser_page, chat_page) == expected
    expect(browser_page.locator("body")).to_have_css("background-color", "rgb(255, 255, 255)")
    expect(browser_page.locator("html")).to_have_css("color-scheme", "light")
    _ = browser_page.screenshot(path=str(tmp_path / "appearance-light.png"))
    chat_page.close()


def test_global_prompt_reset_returns_to_settings(browser_page: Page, browser_server: BrowserServer) -> None:
    """Resetting the app default returns to its settings page."""

    expected_prompt = browser_server.state.config.generation.system_prompt
    browser_server.state.config.generation.system_prompt = "Custom global prompt"

    _open_utility_page(browser_page, "/settings")
    browser_page.once("dialog", lambda dialog: dialog.accept())

    with browser_page.expect_navigation(wait_until="load"):
        browser_page.get_by_test_id("reset-global-prompt-button").click()

    assert browser_server.state.config.generation.system_prompt == expected_prompt
    expect(browser_page).to_have_url(f"{browser_server.base_url}/settings?tab=behaviour")


def _rendered_colourways(page: Page, chat_page: Page) -> dict[str, str]:
    """Sample actual component colours, including the shared-control scope."""

    targets = (
        ("app", '[data-testid="save-global-appearance-button"]', "background-color"),
        (
            "user",
            ".jouzetsu-message.is-user .jouzetsu-message-surface",
            "border-right-color",
        ),
        (
            "assistant",
            ".jouzetsu-message.is-assistant .jouzetsu-message-surface",
            "border-left-color",
        ),
        ("system", ".jouzetsu-dialog-feedback", "border-left-color"),
    )
    colours: dict[str, str] = {}
    for target_page, owners in ((page, ("app", "system")), (chat_page, ("user", "assistant"))):
        colours.update(
            cast(
                dict[str, str],
                target_page.evaluate(
                    """targets => Object.fromEntries(targets.map(([owner, selector, property]) => {
            const element = document.querySelector(selector);
            if (!(element instanceof HTMLElement)) throw new Error(`Missing colour target: ${selector}`);
            return [owner, getComputedStyle(element).getPropertyValue(property)];
        }))""",
                    tuple(target for target in targets if target[0] in owners),
                ),
            )
        )
    return colours


def _seed_scrollable_transcript(server: BrowserServer) -> str:
    """Create a static transcript large enough to exercise the list scroll state."""

    return _seed_transcript(server, 12, _LONG_MESSAGE)


def _seed_transcript(server: BrowserServer, turn_count: int, content: str) -> str:
    """Add a predictable sequence of user and assistant messages to the active chat."""

    chat = server.state.chats[0]
    last_message_id = ""
    for turn in range(turn_count):
        _ = chat.add_message("user", f"User turn {turn}: {content}")
        response = chat.add_message("assistant", f"Assistant turn {turn}: {content}")
        last_message_id = response.id
    return last_message_id


def _configure_paused_streaming_response(server: BrowserServer) -> Event:
    """Configure the browser runtime to pause after rendering a long response."""

    completion_gate = Event()
    server.client.response_content = _STREAMING_RESPONSE
    server.client.first_token_delay_seconds = 0.25
    server.client.completion_gate = completion_gate
    return completion_gate


def _delete_current_chat_in_background(page: Page) -> None:
    assert (
        page.evaluate("""async () => {
        const token = document.querySelector('[data-csrf-token]').dataset.csrfToken;
        const shell = document.getElementById('chat-fragment');
        const response = await fetch(`/chats/${shell.dataset.chatId}/delete`, {method: 'POST',
            headers: {'X-Jouzetsu-CSRF': token, 'HX-Request': 'true'},
            body: new URLSearchParams({chat_id: shell.dataset.chatId, revision: shell.dataset.revision})});
        return response.status;
    }""")
        == 200
    )


def _edit_message_in_background(page: Page, message_id: str, content: str) -> None:
    """Cause an SSE-driven full refresh without using the foreground chat controller."""

    status: object = page.evaluate(
        """async ({ messageId, content }) => {
            const token = document.querySelector('[data-csrf-token]')?.getAttribute('data-csrf-token') || '';
            const body = new URLSearchParams({
                chat_id: document.getElementById("chat-fragment").dataset.chatId,
                revision: document.getElementById("chat-fragment").dataset.revision,
                message_id: messageId,
                content,
                _jouzetsu_csrf: token,
            });
            const response = await fetch('/messages/edit', {
                method: 'POST',
                headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
                body,
            });
            return response.status;
        }""",
        {"messageId": message_id, "content": content},
    )
    assert status == 200


def _wait_for_message_text(page: Page, message_id: str, marker: str) -> None:
    """Wait for the live browser to apply the full fragment containing one marker."""

    page.wait_for_function(
        """({ messageId, marker }) => Array.from(
            document.querySelectorAll('article[data-message-id]'),
        ).some((message) => message.dataset.messageId === messageId && message.innerText.includes(marker))""",
        arg={"messageId": message_id, "marker": marker},
    )


def _wait_for_animation_frames(page: Page) -> None:
    """Let DOM layout and resize observers settle before taking a measurement."""

    page.evaluate(
        """() => new Promise((resolve) => requestAnimationFrame(
            () => requestAnimationFrame(resolve),
        ))"""
    )


def _scroll_metrics(page: Page) -> ScrollMetrics:
    """Read the current and maximum message-list offsets with explicit validation."""

    result: object = page.locator(_MESSAGE_LIST_SELECTOR).evaluate(
        """(element) => ({
            top: element.scrollTop,
            maximum: Math.max(0, element.scrollHeight - element.clientHeight),
        })"""
    )
    if not isinstance(result, dict):
        raise TypeError("message list did not return scroll metrics")
    values: dict[object, object] = cast(dict[object, object], result)
    top = values.get("top")
    maximum = values.get("maximum")
    if (
        isinstance(top, bool)
        or not isinstance(top, int | float)
        or isinstance(maximum, bool)
        or not isinstance(maximum, int | float)
    ):
        raise TypeError("message list returned invalid scroll metrics")
    return {"top": float(top), "maximum": float(maximum)}


def _message_position_metrics(page: Page, selector: str) -> MessagePositionMetrics:
    """Read one message's location relative to the transcript viewport."""

    result: object = page.locator(selector).evaluate(
        """(message) => {
            const messages = document.getElementById('message-list');
            if (!(messages instanceof HTMLElement)) return null;
            return {
                gap: messages.scrollHeight - messages.clientHeight - messages.scrollTop,
                message_top: message.getBoundingClientRect().top - messages.getBoundingClientRect().top,
                top: messages.scrollTop,
            };
        }"""
    )
    if not isinstance(result, dict):
        raise TypeError("message position metrics were unavailable")
    values: dict[object, object] = cast(dict[object, object], result)
    parsed: dict[str, float] = {}
    for key in ("gap", "message_top", "top"):
        value = values.get(key)
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise TypeError(f"message position metric {key} was invalid")
        parsed[key] = float(value)
    return {
        "gap": parsed["gap"],
        "message_top": parsed["message_top"],
        "top": parsed["top"],
    }


def _message_action_layout_metrics(page: Page, selector: str) -> MessageActionLayoutMetrics:
    """Read the available width and wrapped rows of a message action group."""

    result: object = page.locator(selector).evaluate(
        """(message) => {
            const footer = message.querySelector('.jouzetsu-message-footer');
            const actions = message.querySelector('.jouzetsu-message-actions');
            if (!(footer instanceof HTMLElement) || !(actions instanceof HTMLElement)) return null;
            const rows = new Set(Array.from(
                actions.querySelectorAll('.jouzetsu-message-action'),
                (action) => Math.round(action.getBoundingClientRect().top),
            ));
            return {
                actions_width: actions.getBoundingClientRect().width,
                footer_width: footer.getBoundingClientRect().width,
                row_count: rows.size,
            };
        }"""
    )
    if not isinstance(result, dict):
        raise TypeError("message action layout metrics were unavailable")
    values: dict[object, object] = cast(dict[object, object], result)
    actions_width = values.get("actions_width")
    footer_width = values.get("footer_width")
    row_count = values.get("row_count")
    if (
        isinstance(actions_width, bool)
        or not isinstance(actions_width, int | float)
        or isinstance(footer_width, bool)
        or not isinstance(footer_width, int | float)
        or isinstance(row_count, bool)
        or not isinstance(row_count, int)
    ):
        raise TypeError("message action layout metrics were invalid")
    return {
        "actions_width": float(actions_width),
        "footer_width": float(footer_width),
        "row_count": row_count,
    }


def _insert_test_style_rules(page: Page, rules: tuple[str, ...]) -> None:
    """Append temporary test styles through a same-origin sheet permitted by CSP."""

    page.evaluate(
        """(rules) => {
            for (const sheet of document.styleSheets) {
                try {
                    rules.forEach((rule) => sheet.insertRule(rule));
                    return;
                } catch {
                    // Try the next same-origin stylesheet.
                }
            }
            throw new Error('no writable stylesheet for browser test');
        }""",
        list(rules),
    )


def _constrain_message_list_width(page: Page, width: int) -> None:
    """Give a browser test a narrow transcript without depending on window sizing."""

    _insert_test_style_rules(page, (f".jouzetsu-messages {{ width: {width}px !important; }}",))
    _wait_for_animation_frames(page)


def _set_message_scroll_top(page: Page, scroll_top: float) -> None:
    """Set and publish a message-list scroll position as a user scroll would."""

    page.locator(_MESSAGE_LIST_SELECTOR).evaluate(
        """(element, nextScrollTop) => {
            element.scrollTop = nextScrollTop;
            element.dispatchEvent(new Event('scroll'));
        }""",
        scroll_top,
    )


def _message_selector(message_id: str) -> str:
    """Return the transcript-only selector for one server-generated message id."""

    return f'{_MESSAGE_SELECTOR}[data-message-id="{message_id}"]'


def test_two_browsers_keep_independent_urls_and_history(
    browser_page: Page, browser_server: BrowserServer, chromium_browser: Browser
) -> None:
    context = chromium_browser.new_context(base_url=browser_server.base_url)
    other = context.new_page()
    try:
        _open_chat_page(browser_page)
        first_url = browser_page.url
        other.goto(first_url)
        browser_page.get_by_test_id("message-input").fill("Draft in first chat")
        browser_page.get_by_test_id("open-nav-button").click()
        browser_page.get_by_test_id("new-chat-button").click()
        expect(browser_page).not_to_have_url(first_url)
        second_url = browser_page.url.split("?", 1)[0]
        expect(other).to_have_url(first_url)
        expect(other.get_by_test_id("message-input")).to_have_value("Draft in first chat")
        browser_page.go_back()
        expect(browser_page).to_have_url(first_url)
        expect(browser_page.get_by_test_id("message-input")).to_have_value("Draft in first chat")
        browser_page.go_forward()
        expect(browser_page).to_have_url(second_url)
        browser_page.reload()
        expect(browser_page).to_have_url(second_url)
        expect(other).to_have_url(first_url)
    finally:
        context.close()


def test_shared_draft_updates_idle_browser_and_preserves_rejected_local_text(
    browser_page: Page, browser_server: BrowserServer, chromium_browser: Browser
) -> None:
    context = chromium_browser.new_context(base_url=browser_server.base_url)
    other = context.new_page()
    try:
        _open_chat_page(browser_page)
        other.goto(browser_page.url)
        browser_page.route(
            "**/chat/draft",
            lambda route: route.fulfill(status=503, body="Controlled draft failure"),
        )
        browser_page.get_by_test_id("message-input").fill("Keep my unsaved text")
        expect(browser_page.locator("#notice-area")).to_contain_text("Could not save")
        other.get_by_test_id("message-input").fill("Saved by other browser")
        other.wait_for_function(
            "() => Number(document.querySelector('.jouzetsu-composer-form input[name=draft_revision]').value) > 0"
        )
        browser_page.wait_for_function(
            "() => Number(document.getElementById('chat-fragment').dataset.draftRevision) > 0"
        )
        expect(browser_page.get_by_test_id("message-input")).to_have_value("Keep my unsaved text")
        browser_page.unroute("**/chat/draft")
        browser_page.get_by_test_id("message-input").fill("Keep my local correction")
        expect(browser_page.locator("#notice-area")).to_contain_text("changed elsewhere")
        expect(browser_page.get_by_test_id("message-input")).to_have_value("Keep my local correction")
        browser_page.reload()
        expect(browser_page.get_by_test_id("message-input")).to_have_value("Saved by other browser")
    finally:
        context.close()


def test_incoming_edit_preserves_focused_editor_and_stale_save_is_visible(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    chat = browser_server.state.chats[0]
    message = chat.add_message("user", "Original")
    _open_chat_page(browser_page)
    browser_page.get_by_test_id(f"edit-message-{message.id}").click()
    expect(browser_page.get_by_test_id("save-edit-button")).to_be_visible()
    browser_page.get_by_test_id("message-input").fill("My unsaved edit")
    _edit_message_in_background(browser_page, message.id, "Other committed edit")
    _wait_for_message_text(browser_page, message.id, "Other committed edit")
    expect(browser_page.get_by_test_id("message-input")).to_have_value("My unsaved edit")
    browser_page.get_by_test_id("save-edit-button").click()
    expect(browser_page.locator("#notice-area")).to_contain_text("revision changed")
    expect(browser_page.get_by_test_id("message-input")).to_have_value("My unsaved edit")
    assert message.content == "Other committed edit"


@pytest.mark.parametrize("interaction", ["none", "selection", "other-control"])
def test_delayed_editor_focus_respects_intervening_user_interaction(browser_page: Page, interaction: str) -> None:
    _open_chat_page(browser_page)
    assert browser_page.evaluate(
        """async interaction => {
        const {ComposerController} = await import('/static/app/composer.js');
        const input = document.querySelector('[data-composer-input]');
        let other = document.createElement('button');
        document.body.append(other);
        other.focus();
        input.value = 'Selected original text';
        const controller = new ComposerController({isUploadingImages: () => false});
        const requestFrame = window.requestAnimationFrame;
        let focusFrame;
        try {
            window.requestAnimationFrame = callback => { focusFrame = callback; return 1; };
            controller.focusInput(input);
        } finally {
            window.requestAnimationFrame = requestFrame;
        }
        if (interaction === 'selection') {
            input.focus();
            input.select();
        } else if (interaction === 'other-control') {
            const target = document.createElement('button');
            document.body.append(target);
            target.focus();
            other.remove();
            other = target;
        }
        focusFrame(performance.now());
        const valid = interaction === 'other-control' ? document.activeElement === other
            : document.activeElement === input && input.selectionStart === (interaction === 'selection' ? 0 : input.value.length)
                && input.selectionEnd === input.value.length;
        other.remove();
        return valid;
    }""",
        interaction,
    )


def test_incoming_deletion_preserves_the_local_message_editor(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    chat = browser_server.state.chats[0]
    message = chat.add_message("user", "Original to be deleted")
    _open_chat_page(browser_page)
    browser_page.get_by_test_id(f"edit-message-{message.id}").click()
    expect(browser_page.get_by_test_id("save-edit-button")).to_be_visible()
    browser_page.get_by_test_id("message-input").fill("Keep my local edit")
    assert (
        browser_page.evaluate(
            """async (messageId) => {
            const token = document.querySelector('[data-csrf-token]').dataset.csrfToken;
            const shell = document.getElementById('chat-fragment');
            const response = await fetch(`/messages/${messageId}/delete`, {method: 'POST',
                headers: {'X-Jouzetsu-CSRF': token, 'HX-Request': 'true'},
                body: new URLSearchParams({chat_id: shell.dataset.chatId, revision: shell.dataset.revision})});
            return response.status;
        }""",
            message.id,
        )
        == 200
    )
    expect(browser_page.locator("#notice-area")).to_contain_text("message was deleted")
    expect(browser_page.get_by_test_id("message-input")).to_have_value("Keep my local edit")
    browser_page.get_by_test_id("save-edit-button").click()
    expect(browser_page.locator("#notice-area")).to_contain_text("revision changed")
    assert not chat.messages
    expect(browser_page.get_by_test_id("message-input")).to_have_value("Keep my local edit")
    browser_page.get_by_test_id("cancel-edit-button").click()
    expect(browser_page.get_by_test_id("message-input")).to_have_value("")


def _image_choice(name: str) -> ModelChoice:
    return ModelChoice(workflow_key(new_backend_id(), name), name)


def _seed_source_image(server: BrowserServer, *, data: bytes | None = None) -> ImageAttachment:
    image = server.state.images.store(image_bytes() if data is None else data, "original.png")
    server.state.chats[0].messages.append(Message(role="user", content="Original", images=(image,)))
    return image


def _paired_workflows() -> tuple[ModelChoice, ModelChoice]:
    width = WorkflowParameter("8.width", "Width", 1024, 64, 4096, 16, dimension="width")
    denoise = WorkflowParameter("9.denoise", "Denoise", 1.0, 0, 1, 0.05)
    text = replace(_image_choice("Ink: XL"), workflow_parameters=(width, denoise, SEED_PARAMETER))
    edit = ModelChoice(
        text.key + " - Image to image",
        "Edit alias",
        workflow_parameters=(
            SOURCE_PARAMETER,
            replace(denoise, default=0.65),
            replace(width, key="21.width"),
            SEED_PARAMETER,
        ),
    )
    return text, edit


def _open_image_prompt(
    page: Page, text: str | None = None, *, keyboard: bool = False
) -> tuple[Locator, Locator, Locator]:
    page.get_by_test_id("composer-menu-toggle").click()
    button = page.get_by_test_id("generate-image-button")
    if keyboard:
        button.press("Enter")
    else:
        button.click()
    dialog = page.get_by_role("dialog", name="Generate image")
    prompt = dialog.get_by_role("textbox", name="Image prompt")
    expect(prompt).to_be_focused()
    if text is not None:
        prompt.fill(text)
    return dialog, dialog.get_by_role("combobox", name="Workflow"), prompt


def _configure_comfyui_backend(browser_server: BrowserServer) -> BackendConfig:
    from jouzetsu.backend_models import BackendKind

    config = browser_server.state.config
    studio = replace(config.backends.backends[0], kind=BackendKind.COMFYUI, name="Studio")
    config.backends = replace(config.backends, backends=(studio,), default_backend_id=None)
    return studio


def _configure_memory_release(
    browser_server: BrowserServer, monkeypatch: pytest.MonkeyPatch
) -> tuple[BackendConfig, AsyncMock, AsyncMock]:
    studio = _configure_comfyui_backend(browser_server)
    idle = AsyncMock(return_value=True)
    release = AsyncMock()
    monkeypatch.setattr(browser_server.client, "is_idle", idle, raising=False)
    monkeypatch.setattr(browser_server.client, "free_memory", release, raising=False)
    return studio, idle, release


def _memory_workflows(studio: BackendConfig) -> tuple[ModelChoice, ...]:
    other = replace(studio, id=new_backend_id(), name="Other")
    return tuple(
        ModelChoice(
            workflow_key(backend.id, "Ink"),
            f"{backend.name} / Ink",
            workflow_parameters=(SEED_PARAMETER,),
            memory_release_backend=backend,
        )
        for backend in (other, studio)
    )


def _open_menu_with_inactive_action(page: Page, action: Literal["unload", "free-memory"]) -> Locator:
    """Distinguish confirmed inactivity from the disabled state while a check is pending."""
    with page.expect_request_finished(lambda request: f"/{action}/ready" in request.url) as checked:
        page.get_by_test_id("composer-menu-toggle").click()
    response = checked.value.response()
    assert response and response.ok
    assert response.json() == {"ready": False}
    return page.locator("[data-composer-menu]")


def test_composer_free_vram_tracks_the_selected_server_and_its_queue(
    touch_browser_page: Page, browser_server: BrowserServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    page = touch_browser_page
    studio, idle, release = _configure_memory_release(browser_server, monkeypatch)
    idle.return_value = False
    choices = _memory_workflows(studio)
    with patch("jouzetsu.web.view_models._image_workflows", return_value=choices):
        page.clock.install()
        _open_chat_page(page)
        dialog, workflow, _ = _open_image_prompt(page)
        _ = workflow.select_option(choices[1].key)
        page.keyboard.press("Escape")
        expect(dialog).to_be_hidden()
        menu = _open_menu_with_inactive_action(page, "free-memory")
        free = menu.get_by_role("button", name="Free VRAM")
        unload = menu.get_by_role("button", name="Unload")
        expect(free).to_be_disabled()
        expect(unload).to_be_disabled()
        assert menu.locator("[data-memory-action]").evaluate_all(
            "([a, b]) => a.offsetTop === b.offsetTop && a.offsetLeft < b.offsetLeft"
        )
        idle.return_value = True
        page.clock.fast_forward(5000)
        expect(free).to_be_enabled()
        page.once("dialog", lambda confirmation: confirmation.dismiss())
        free.tap()
        release.assert_not_awaited()
        page.get_by_test_id("composer-menu-toggle").tap()
        page.once("dialog", lambda confirmation: confirmation.accept())
        with page.expect_request(f"**/settings/backends/{studio.id}/free-memory") as request:
            free.tap()
        expect(page.locator("#notice-area")).to_contain_text("VRAM release requested")
        assert "prompt=" not in (request.value.post_data or "")
        release.assert_awaited_once()
        assert not browser_server.state.chats[0].messages


def test_free_vram_keeps_readiness_only_for_the_same_server_configuration(
    browser_page: Page, browser_server: BrowserServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    studio, idle, _ = _configure_memory_release(browser_server, monkeypatch)
    with patch("jouzetsu.web.view_models._image_workflows", return_value=_memory_workflows(studio)[1:]):
        _open_chat_page(browser_page)
        browser_page.get_by_test_id("composer-menu-toggle").click()
        button = browser_page.locator('[data-memory-action="free-memory"]')
        expect(button).to_be_enabled()
        idle.return_value = False
        # A draft refresh can replace the closed image dialog between pointer down and click.
        states = button.evaluate("""async button => {
            const { synchronizeMemoryActions } = await import('/static/app/backends.js');
            const replaceForm = changed => {
                const next = button.form.cloneNode(true);
                if (changed) next.elements.backend_fingerprint.value = 'changed';
                button.form.replaceWith(next);
                synchronizeMemoryActions();
                return button.disabled;
            };
            return [replaceForm(false), replaceForm(true)];
        }""")
        assert states == [False, True]


def test_free_vram_targets_the_selected_workflow_without_submitting_the_prompt(
    touch_browser_page: Page, browser_server: BrowserServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    page = touch_browser_page
    studio, _, release = _configure_memory_release(browser_server, monkeypatch)
    release.side_effect = [ValueError("ComfyUI is busy"), None]
    choices = _memory_workflows(studio)
    with patch("jouzetsu.web.view_models._image_workflows", return_value=choices) as available:
        _expose_event_source(page)
        _open_chat_page(page)
        dialog, workflow, prompt = _open_image_prompt(page)
        free = dialog.get_by_role("button", name="Free VRAM")
        page.once("dialog", lambda confirmation: confirmation.dismiss())
        free.tap()
        release.assert_not_awaited()
        _ = workflow.select_option(choices[1].key)
        page.on("dialog", lambda confirmation: confirmation.accept())
        free.tap()
        expect(dialog.get_by_role("alert")).to_have_text("ComfyUI is busy")
        release.assert_awaited_once()
        prompt.fill("Keep my prompt")
        seed = dialog.get_by_role("spinbutton", name="Seed")
        seed.fill("123")
        with page.expect_request(f"**/settings/backends/{studio.id}/free-memory") as request:
            free.tap()
        assert "prompt=" not in (request.value.post_data or "")
        expect(dialog.get_by_role("status")).to_have_text("VRAM release requested")
        assert release.await_count == 2
        expect(prompt).to_have_value("Keep my prompt")
        expect(seed).to_have_value("123")
        expect(workflow).to_have_value(choices[1].key)
        expect(free).to_be_enabled()
        assert dialog.evaluate("d => d.scrollWidth === d.clientWidth")
        available.return_value = choices[1:]
        _refresh_chat_from_event(page)
        expect(dialog.get_by_role("status")).to_have_text("VRAM release requested")
        available.return_value = choices[:1]
        _refresh_chat_from_event(page)
        expect(workflow).to_have_value("")
        expect(free).to_be_hidden()
        assert not browser_server.state.chats[0].messages


def test_free_vram_preserves_pending_image_draft_retry(
    browser_page: Page, browser_server: BrowserServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    page = browser_page
    backend, _, _ = _configure_memory_release(browser_server, monkeypatch)
    discovery = ModelDiscovery(True, browser_server.client.descriptors)
    with patch.object(browser_server.state.inference, "discovery", return_value=discovery):
        _expose_event_source(page)
        _open_chat_page(page)
        dialog, _, prompt = _open_image_prompt(page)
        pending: list[Route] = []
        page.route(f"**/settings/backends/{backend.id}/free-memory", lambda route: pending.append(route))
        page.once("dialog", lambda confirmation: confirmation.accept())
        dialog.get_by_role("button", name="Free VRAM").click()
        _refresh_chat_from_event(page)
        expect(dialog.get_by_role("button", name="Requesting…")).to_be_disabled()
        page.route("**/chat/image-draft", lambda route: route.fulfill(status=503), times=1)
        prompt.fill("Recover this")
        retry = dialog.get_by_role("button", name="Retry", exact=True)
        expect(retry).to_be_visible()
        pending[0].continue_()
        expect(dialog.get_by_role("status")).to_have_text("VRAM release requested")
        retry.click()
        expect(retry).to_be_hidden()
        draft = browser_server.state.chats[0].image_draft
        assert draft and draft.prompt == "Recover this"


def test_image_draft_syncs_without_generation_and_survives_reload(
    browser_page: Page, browser_server: BrowserServer, chromium_browser: Browser
) -> None:
    choices = (
        _image_choice("Landscape"),
        replace(
            _image_choice("Portrait: ink"),
            workflow_parameters=(WorkflowParameter("5.steps", "Steps", 4, 1, 32, 1), SEED_PARAMETER),
        ),
    )
    chat = browser_server.state.chats[0]
    text = "  Night market\n東京 & Melbourne  "
    with (
        patch("jouzetsu.web.view_models._image_workflows", return_value=choices),
        chromium_browser.new_context(base_url=browser_server.base_url) as context,
    ):
        _open_chat_page(browser_page)
        other = context.new_page()
        _open_chat_page(other)
        remote, remote_workflow, remote_prompt = _open_image_prompt(other)
        dialog, workflow, prompt = _open_image_prompt(browser_page)
        steps = dialog.get_by_role("spinbutton", name="Steps")
        seed = dialog.get_by_role("spinbutton", name="Seed")
        expect(steps).not_to_be_visible()
        _ = workflow.select_option(choices[1].key)
        expect(steps).to_have_value("4")
        remote_seed = remote.get_by_role("spinbutton", name="Seed")
        expect(remote_workflow).to_have_value(choices[1].key)
        steps.fill("16")
        seed.fill("0")
        expect(remote_seed).to_have_value("0")
        prompt.fill(text)
        browser_page.keyboard.press("Escape")
        expect(remote_prompt).to_have_value(text)
        browser_page.reload()
        _ = _open_image_prompt(browser_page)
        expect(workflow).to_have_value(choices[1].key)
        expect(prompt).to_have_value(text)
        expect(steps).to_have_value("16")
        expect(seed).to_have_value("0")
        dialog.get_by_role("button", name="Reset settings").click()
        expect(steps).to_have_value("4")
        expect(remote_seed).to_have_value("")
        expect(prompt).to_have_value(text)
        remote_prompt.fill("")
        expect(prompt).to_have_value("")
        assert chat.image_draft is not None and chat.image_draft.prompt == ""
        assert chat.draft_revision == chat.revision == 0
        assert not chat.messages and not browser_server.client.requests


def test_newer_image_draft_arriving_before_save_acknowledgement_is_applied(browser_page: Page) -> None:
    with patch("jouzetsu.web.view_models._image_workflows", return_value=(_image_choice("Ink"),)):
        _open_chat_page(browser_page)
        other = browser_page.context.new_page()
        other.goto(browser_page.url)
        _, _, remote_prompt = _open_image_prompt(other)
        dialog, _, prompt = _open_image_prompt(browser_page)
        _hold_next_response(browser_page, "/chat/image-draft")
        prompt.fill("First edit")
        expect(remote_prompt).to_have_value("First edit")
        with browser_page.expect_response(
            lambda response: "/fragments/chat/composer?" in response.url and "Second edit" in response.text()
        ):
            remote_prompt.fill("Second edit")
        browser_page.evaluate("window.releaseResponse()")
        expect(prompt).to_have_value("Second edit")
        expect(dialog).to_have_attribute("data-image-draft-revision", "2")
        other.close()


def test_workflow_refresh_during_save_applies_after_acknowledgement(browser_page: Page) -> None:
    text, edit = _paired_workflows()
    with patch("jouzetsu.web.view_models._image_workflows", return_value=(text, edit)) as available:
        _expose_event_source(browser_page)
        _open_chat_page(browser_page)
        dialog, workflow, prompt = _open_image_prompt(browser_page)
        _hold_next_response(browser_page, "/chat/image-draft")
        prompt.fill("Saved during refresh")
        browser_page.wait_for_function("() => Boolean(window.releaseResponse)")
        available.return_value = (text,)
        _refresh_chat_from_event(browser_page)
        generate = dialog.get_by_role("button", name="Generate", exact=True)
        expect(generate).to_be_disabled()
        browser_page.evaluate("window.releaseResponse()")
        expect(generate).to_be_enabled()
        expect(workflow).to_have_value(text.key)
        expect(prompt).to_have_value("Saved during refresh")
        expect(dialog.get_by_role("combobox", name="Source image")).to_be_hidden()


def test_image_draft_remains_editable_while_all_workflows_are_offline(browser_page: Page) -> None:
    choice = replace(_image_choice("Ink"), workflow_parameters=(SEED_PARAMETER,))
    with patch("jouzetsu.web.view_models._image_workflows", return_value=(choice,)) as available:
        _open_chat_page(browser_page)
        dialog, workflow, prompt = _open_image_prompt(browser_page)
        seed = dialog.get_by_role("spinbutton", name="Seed")
        seed.fill("351")
        prompt.fill("Original")
        browser_page.keyboard.press("Escape")
        expect(browser_page.locator("[data-image-dialog]")).to_have_attribute("data-image-draft-revision", "1")
        available.return_value = ()
        browser_page.reload()
        _ = _open_image_prompt(browser_page)
        expect(dialog.get_by_role("button", name="Generate", exact=True)).to_be_disabled()
        expect(prompt).to_have_value("Original")
        prompt.fill("Edit while offline")
        expect(dialog).to_have_attribute("data-image-draft-revision", "2")
        available.return_value = (choice,)
        browser_page.reload()
        _ = _open_image_prompt(browser_page)
        expect(workflow).to_have_value(choice.key)
        expect(prompt).to_have_value("Edit while offline")
        expect(seed).to_have_value("351")


@pytest.mark.parametrize("close", [True, False])
def test_failed_image_draft_retries_independently_of_composer(
    browser_page: Page, browser_server: BrowserServer, close: bool
) -> None:
    with patch("jouzetsu.web.view_models._image_workflows", return_value=(_image_choice("Ink"),)):
        _open_chat_page(browser_page)
        browser_page.route("**/chat/image-draft", lambda route: route.fulfill(status=503), times=1)
        dialog, _, _ = _open_image_prompt(browser_page, "Recover this")
        if close:
            browser_page.keyboard.press("Escape")
        feedback = browser_page.locator("#notice-area") if close else dialog
        feedback.get_by_role("button", name="Retry", exact=True).click()
        expect(browser_page.locator("[data-image-dialog]")).to_have_attribute("data-image-draft-revision", "1")
        expect(feedback.get_by_role("alert")).not_to_be_visible()
        chat = browser_server.state.chats[0]
        assert chat.image_draft and chat.image_draft.prompt == "Recover this"
        assert chat.draft_revision == 0 and not chat.messages


type ImageStream = tuple[ModelRef, Callable[[ImageProgress | ImageResult], None]]


@pytest.fixture()
def image_stream(browser_server: BrowserServer, monkeypatch: pytest.MonkeyPatch) -> Iterator[ImageStream]:
    """Let browser assertions drive image progress without timing the backend's steps."""
    backend = _configure_comfyui_backend(browser_server)
    model = ModelRef(backend.id, backend.models[0].descriptor.key)
    workflow = Workflow.load(Path(__file__).parents[1] / "examples" / "comfyui" / "FLUX.2 Klein 4B.json")
    discovery = ModelDiscovery(
        True, (backend.models[0].descriptor,), workflow_parameters={model.model_id: workflow.parameters}
    )
    events: SimpleQueue[ImageProgress | ImageResult | None] = SimpleQueue()

    async def stream() -> AsyncGenerator[ImageProgress | ImageResult]:
        yield ImageProgress("pending", position=2)
        while (event := await asyncio.to_thread(events.get)) is not None:
            yield event
            if isinstance(event, ImageResult):
                return

    def prepare_image(request: GenerationRequest) -> PreparedImage:
        settings = workflow.resolve(request.image_inputs, has_source=False)
        return PreparedImage(stream(), workflow.batch_size(settings))

    monkeypatch.setattr(browser_server.client, "prepare_image", prepare_image, raising=False)
    with patch.object(browser_server.state.inference, "discovery", return_value=discovery):
        try:
            yield model, events.put
        finally:
            events.put(None)


@pytest.mark.parametrize("viewport_width", [390, 960])
def test_image_progress_updates_in_place_and_preview_expires(
    browser_page: Page, browser_server: BrowserServer, image_stream: ImageStream, viewport_width: int
) -> None:
    browser_page.set_viewport_size({"width": viewport_width, "height": 844})
    _, emit = image_stream
    result = browser_server.state.images.store(image_bytes(color="green"), "finished.png")
    browser_page.clock.install()
    _open_chat_page(browser_page)
    dialog, _, _ = _open_image_prompt(browser_page, "Mountain")
    dialog.get_by_role("button", name="Generate", exact=True).click()
    status = browser_page.get_by_test_id("composer-action-status")
    expect(status).to_contain_text("ComfyUI #2")
    surface = browser_page.locator("#message-list .jouzetsu-message-surface")
    pending = surface.locator("[data-streaming-pending]")
    expect(pending).to_be_visible()
    prompt = browser_page.locator("#message-list .jouzetsu-image-prompt")
    expect(prompt.locator("summary")).to_be_visible()
    expect(prompt.locator(".jouzetsu-message-text")).to_have_text("Mountain")
    queued_bounds = surface.bounding_box()
    eta = status.locator("[data-image-eta-seconds]")
    expect(eta).to_have_count(0)
    frame = ImagePreview("image/png", image_bytes(size=(320, 640)))
    emit(
        ImageProgress(
            "running",
            operation=ImageOperation.SAMPLING,
            steps=(2, 8),
            preview=frame,
            estimated_end_at=time.monotonic() + 30,
        )
    )
    expect(status).to_contain_text("Sampling")
    expect(status).to_contain_text("Step 2/8")
    expect(status.get_by_role("progressbar", name="Image sampling progress")).to_have_attribute(
        "aria-valuenow", "25.000"
    )
    preview = browser_page.get_by_role("img", name="Generation preview")
    expect(preview).to_be_visible()
    browser_page.wait_for_function("() => document.querySelector('[data-image-preview]')?.naturalWidth > 0")
    expect(pending).to_be_hidden()
    expect(surface.get_by_role("link")).to_have_count(0)
    expect(preview).to_have_css("object-fit", "contain")
    preview_bounds = preview.bounding_box()
    assert preview_bounds and preview_bounds["width"] == preview_bounds["height"]
    assert surface.bounding_box() == queued_bounds
    expect(eta).to_be_visible()
    seconds = eta.locator("span")
    initial = int(seconds.inner_text())
    browser_page.clock.fast_forward(2000)
    assert 0 < int(seconds.inner_text()) < initial
    decoding = ImageProgress("running", operation=ImageOperation.DECODING, preview=frame)
    emit(decoding)
    expect(status).to_contain_text("Decoding")
    expect(status).not_to_contain_text("Step")
    expect(eta).to_have_count(0)
    expect(status.get_by_role("progressbar")).to_have_count(0)
    expect(preview).to_be_visible()
    emit(replace(decoding, steps=(2, 4), estimated_end_at=time.monotonic() + 10))
    expect(status).to_contain_text("Step 2/4")
    expect(status.get_by_role("progressbar", name="Image decoding progress")).to_have_attribute(
        "aria-valuenow", "50.000"
    )
    expect(eta).to_be_visible()
    assert 0 < int(seconds.inner_text()) <= 10
    browser_page.clock.fast_forward(12000)
    expect(eta).to_be_hidden()
    emit(ImageProgress("downloading"))
    expect(status).to_contain_text("Downloading")
    expect(eta).to_have_count(0)
    expect(browser_page.locator("[data-image-preview]")).to_be_hidden()
    expect(browser_page.locator("[data-image-preview][src]")).to_have_count(0)
    expect(pending).to_be_visible()
    assert surface.bounding_box() == queued_bounds
    prompt.locator("summary").click()
    emit(ImageResult((result,), ImageGeneration((), 1.0)))
    finished = browser_page.get_by_alt_text("finished.png")
    expect(finished).to_be_visible()
    assert finished.bounding_box() == preview_bounds
    assert surface.bounding_box() == queued_bounds
    expect(prompt.locator(".jouzetsu-message-text")).to_be_visible()
    expect(preview).to_have_count(0)


@pytest.mark.parametrize(("width", "count"), [(960, 2), (390, 3), (390, ImageLimits().max_images_per_message)])
def test_pending_image_batch_matches_the_finished_grid(
    browser_page: Page, browser_server: BrowserServer, image_stream: ImageStream, width: int, count: int
) -> None:
    page = browser_page
    page.set_viewport_size({"width": width, "height": 844})
    _, emit = image_stream
    _open_chat_page(page)
    dialog, _, _ = _open_image_prompt(page, "Mountain")
    dialog.get_by_role("spinbutton", name="Batch size").fill(str(count))
    dialog.get_by_role("button", name="Generate", exact=True).click()
    gallery = page.get_by_test_id("message-list").get_by_test_id("image-gallery")
    pending = gallery.locator("div:has([data-streaming-pending]):visible")
    expect(pending).to_have_count(count)
    expect(gallery.get_by_role("status")).to_have_count(1)
    tiles = [tile.bounding_box() for tile in pending.all()]
    bounds = gallery.bounding_box()
    emit(ImageProgress("running", preview=ImagePreview("image/png", image_bytes())))
    expect(gallery.get_by_role("img", name="Generation preview")).to_be_in_viewport(ratio=1)
    expect(pending).to_have_count(0)
    assert gallery.bounding_box() == bounds
    emit(ImageProgress("downloading"))
    expect(pending).to_have_count(count)
    results = tuple(
        browser_server.state.images.store(image_bytes(color=f"#{index:06x}"), f"{index}.png") for index in range(count)
    )
    emit(ImageResult(results, ImageGeneration((), 1.0)))
    saved = gallery.get_by_role("link")
    expect(saved).to_have_count(count)
    assert [link.bounding_box() for link in saved.all()] == tiles


def test_slow_preview_loads_skip_obsolete_frames_and_expire_on_download(
    browser_page: Page, image_stream: ImageStream
) -> None:
    _, emit = image_stream
    page = browser_page
    pending: list[Route] = []
    page.route("**/image-preview/**", lambda route: pending.append(route))
    _expose_event_source(page)
    _open_chat_page(page)
    dialog, _, _ = _open_image_prompt(page, "Mountain")
    dialog.get_by_role("button", name="Generate", exact=True).click()
    status = page.get_by_test_id("composer-action-status")
    expect(status).to_contain_text("ComfyUI #2")
    preview = ImagePreview("image/png", image_bytes())
    for step in range(1, 4):
        emit(ImageProgress("running", operation=ImageOperation.SAMPLING, steps=(step, 4), preview=replace(preview)))
        expect(status).to_contain_text(f"Step {step}/4")
    _refresh_chat_from_event(page)
    assert len(pending) == 1
    with page.expect_request("**/image-preview/**"):
        pending[0].fulfill(content_type=preview.media_type, body=preview.data)
    expect(page.get_by_role("img", name="Generation preview")).to_be_visible()
    assert pending[1].request.url.endswith("?v=3")
    emit(ImageProgress("downloading"))
    expect(status).to_contain_text("Downloading")
    pending[1].fulfill(content_type=preview.media_type, body=preview.data)
    expect(page.locator("[data-image-preview][src]")).to_have_count(0)
    expect(page.locator("[data-streaming-pending]")).to_be_visible()
    page.get_by_test_id("stop-generation-button").click()
    expect(page.locator("[data-image-preview]")).to_have_count(0)


def test_regeneration_preview_occupies_the_saved_gallery_position(
    browser_page: Page, browser_server: BrowserServer, image_stream: ImageStream
) -> None:
    model, emit = image_stream
    images = tuple(
        browser_server.state.images.store(image_bytes(color=color), f"{color}.png") for color in ("red", "blue")
    )
    message = Message(
        role="assistant",
        content="Mountain",
        images=images,
        attributions=(GenerationAttribution(model, "Studio", "Edit"),),
    )
    browser_server.state.chats[0].messages.append(message)
    _expose_event_source(browser_page)
    _open_chat_page(browser_page)
    gallery = browser_page.get_by_test_id("message-list").get_by_test_id("image-gallery")
    saved = gallery.get_by_role("link")
    expect(saved).to_have_count(2)
    original = gallery.bounding_box()
    assert original
    pending: list[Route] = []
    browser_page.route("**/image-preview/**", lambda route: pending.append(route), times=1)
    browser_page.get_by_role("button", name="Regenerate image").click()
    expect(browser_page.get_by_test_id("composer-action-status")).to_contain_text("ComfyUI #2")
    assert gallery.bounding_box() == original
    with browser_page.expect_request("**/image-preview/**"):
        emit(ImageProgress("running", preview=ImagePreview("image/png", image_bytes())))
    expect(saved).to_have_count(2)
    pending[0].fulfill(status=404)
    browser_page.wait_for_function("() => document.querySelector('[data-image-preview]')?.complete")
    expect(saved).to_have_count(2)
    emit(ImageProgress("running", preview=ImagePreview("image/png", image_bytes(size=(96, 32)))))
    frame = gallery.get_by_role("img", name="Generation preview")
    expect(frame).to_be_visible()
    expect(saved).to_have_count(0)
    assert gallery.locator(".jouzetsu-generation-tile").bounding_box() == original
    frame.evaluate("image => { window.loadedFrame = image; }")
    _refresh_chat_from_event(browser_page)
    assert frame.evaluate("image => image === window.loadedFrame")
    emit(ImageResult(tuple(reversed(images)), ImageGeneration((), 1.0)))
    expect(browser_page.get_by_role("button", name="Regenerate image")).to_be_visible()
    expect(saved).to_have_count(2)
    expect(saved.first.get_by_role("img")).to_have_attribute("alt", "blue.png")
    assert gallery.bounding_box() == original


def test_paired_workflow_switches_with_chat_source_across_tabs(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    text, edit = _paired_workflows()
    chat = browser_server.state.chats[0]
    image = _seed_source_image(browser_server)
    with patch("jouzetsu.web.view_models._image_workflows", return_value=(edit, text)):
        _open_chat_page(browser_page)
        browser_page.route("**/chat/generate-image", lambda route: route.fulfill(status=409, body="Workflow changed"))
        other = browser_page.context.new_page()
        other.goto(browser_page.url)
        remote, remote_workflow, _ = _open_image_prompt(other)
        dialog, workflow, prompt = _open_image_prompt(browser_page, "Draw a landscape")
        expect(workflow.locator("option")).to_have_text([text.label])
        expect(workflow).to_have_value(text.key)
        source = dialog.get_by_role("combobox", name="Source image")
        generate = dialog.get_by_role("button", name="Generate", exact=True)

        def submit() -> dict[str, list[str]]:
            with browser_page.expect_response("**/chat/generate-image") as submitted:
                generate.click()
            return parse_qs(submitted.value.request.post_data or "", keep_blank_values=True)

        width = dialog.get_by_role("spinbutton", name="Width")
        denoise = dialog.get_by_role("spinbutton", name="Denoise")
        width.fill("1280")
        _ = source.select_option(image.id)
        expect(workflow).to_have_value(edit.key)
        expect(dialog.get_by_role("spinbutton").first).to_have_accessible_name("Width")
        expect(denoise).to_have_value("0.65")
        expect(width).to_have_value("1280")
        expect(remote_workflow).to_have_value(edit.key)
        expect(remote.get_by_role("combobox", name="Source image")).to_have_value(image.id)
        body = submit()
        assert body["workflow"] == [edit.key] and body["source_id"] == [image.id]
        assert body["parameter.9.denoise"] == ["0.65"]
        assert body["parameter.21.width"] == ["1280"] and "parameter.8.width" not in body
        expect(dialog.get_by_role("alert")).to_have_text("Workflow changed")
        width.fill("768")
        dialog.get_by_role("button", name="Remove source").click()
        expect(width).to_have_value("768")
        expect(denoise).to_have_value("1.0")
        expect(prompt).to_have_value("Draw a landscape")
        expect(remote_workflow).to_have_value(text.key)
        assert chat.image_draft and chat.image_draft.source is None
        assert dict(chat.image_draft.parameters) == {"8.width": "768", "9.denoise": "1.0", "seed": ""}
        body = submit()
        assert body["workflow"] == [text.key] and body["source_id"] == [""]
        assert body["parameter.9.denoise"] == ["1.0"]
        assert body["parameter.8.width"] == ["768"] and "parameter.21.width" not in body
        other.close()


def test_paired_workflow_upload_restores_the_right_settings(
    touch_browser_page: Page, browser_server: BrowserServer
) -> None:
    page = touch_browser_page
    text, edit = _paired_workflows()
    chat = browser_server.state.chats[0]
    with patch("jouzetsu.web.view_models._image_workflows", return_value=(text, edit)):
        _expose_event_source(page)
        _open_chat_page(page)
        dialog, workflow, _ = _open_image_prompt(page, "Edit the scene")
        dialog.get_by_role("spinbutton", name="Seed").fill("42")
        upload = dialog.locator("[data-source-file]")
        url = f"**/chats/{chat.id}/images"
        page.route(url, lambda route: route.fulfill(status=500), times=1)
        upload.set_input_files({"name": "failed.png", "mimeType": "image/png", "buffer": image_bytes()})
        expect(dialog.get_by_role("alert")).to_contain_text("Could not save images")
        expect(workflow).to_have_value(text.key)
        with page.expect_response(url):
            upload.set_input_files({"name": "source.png", "mimeType": "image/png", "buffer": image_bytes()})
        expect(workflow).to_have_value(edit.key)
        expect(dialog.get_by_role("button", name="Generate", exact=True)).to_be_in_viewport(ratio=1)
        draft = chat.image_draft
        assert draft and draft.source and workflow_key(draft.workflow.backend_id, draft.workflow.model_id) == edit.key
        assert dict(draft.parameters) == {"21.width": "1024", "9.denoise": "0.65", "seed": "42"}
        page.reload()
        _ = _open_image_prompt(page)
        expect(workflow).to_have_value(edit.key)
        source = dialog.get_by_role("combobox", name="Source image")
        expect(source).to_have_value(draft.source.id)
        source.focus()
        with page.expect_response("**/chat/image-draft"):
            _ = source.select_option("")
        expect(workflow).to_have_value(text.key)
        assert chat.image_draft_source is None
        _refresh_chat_from_event(page)
        expect(source.locator("option")).to_have_count(1)


def test_paired_workflow_keeps_a_legacy_text_draft_source_inactive(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    chat = browser_server.state.chats[0]
    image = browser_server.state.images.store(image_bytes(), "old.png")
    model = ModelRef(new_backend_id(), "Ink")
    chat.image_draft = ImageDraft(model, "Landscape", 1, source=image)
    text = ModelChoice(workflow_key(model.backend_id, model.model_id), "Landscape")
    edit = ModelChoice(text.key + " - Image to image", "Edit", workflow_parameters=(SOURCE_PARAMETER,))
    other = replace(_image_choice("Ink - Image to image"), workflow_parameters=(SOURCE_PARAMETER,))
    with patch("jouzetsu.web.view_models._image_workflows", return_value=(text, edit, other)):
        _open_chat_page(browser_page)
        dialog, workflow, prompt = _open_image_prompt(browser_page)
        expect(workflow.locator("option")).to_have_text([text.label, other.label])
        expect(workflow).to_have_value(text.key)
        source = dialog.get_by_role("combobox", name="Source image")
        expect(source).to_have_value("")
        with browser_page.expect_response("**/chat/image-draft"):
            prompt.fill("New landscape")
        assert chat.image_draft_source == image
        _ = source.select_option(image.id)
        expect(workflow).to_have_value(edit.key)


def test_paired_workflow_keeps_incompatible_inputs_and_dimensions_separate(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    image = _seed_source_image(browser_server)
    text, edit = _paired_workflows()
    width = text.workflow_parameters[0]
    height = replace(width, key="8.height", label="Height", dimension="height")
    custom = WorkflowParameter("4.style", "Negative prompt", "ink", choices=("ink", "paint"))
    text = replace(text, workflow_parameters=(width, height, custom))
    edit = replace(
        edit,
        workflow_parameters=(
            SOURCE_PARAMETER,
            WorkflowParameter(NEGATIVE_KEY, "Negative prompt", "blur"),
            WorkflowParameter("5.scale", "Megapixels", 1.0, 0.1, 3.0, 0.1),
        ),
    )
    with patch("jouzetsu.web.view_models._image_workflows", return_value=(text, edit)):
        _open_chat_page(browser_page)
        dialog, _, _ = _open_image_prompt(browser_page)
        aspect = dialog.get_by_role("combobox", name="Apply aspect ratio")
        style = dialog.get_by_role("combobox", name="Negative prompt")
        _ = style.select_option("paint")
        _ = aspect.select_option("16:9")
        _ = dialog.get_by_role("combobox", name="Source image").select_option(image.id)
        expect(aspect).to_be_hidden()
        expect(style).to_be_hidden()
        dialog.locator("summary").filter(has_text="Negative prompt").click()
        expect(dialog.get_by_role("textbox", name="Negative prompt")).to_have_value("blur")
        with browser_page.expect_response(
            lambda response: (
                response.url.endswith("/chat/image-draft")
                and "parameter.5.scale=1.5" in (response.request.post_data or "")
            )
        ):
            dialog.get_by_role("spinbutton", name="Megapixels").fill("1.5")
        draft = browser_server.state.chats[0].image_draft
        assert draft and dict(draft.parameters) == {NEGATIVE_KEY: "blur", "5.scale": "1.5"}
        dialog.get_by_role("button", name="Remove source").click()
        expect(style).to_have_value("paint")
        expect(aspect).to_be_visible()
        expect(dialog.get_by_role("spinbutton", name="Width")).to_have_value("1360")


def test_paired_workflow_preserves_mode_settings_on_refresh(browser_page: Page, browser_server: BrowserServer) -> None:
    text, edit = _paired_workflows()
    image = _seed_source_image(browser_server)
    with patch("jouzetsu.web.view_models._image_workflows", return_value=(text, edit)):
        _expose_event_source(browser_page)
        _open_chat_page(browser_page)
        dialog, _, prompt = _open_image_prompt(browser_page)
        denoise = dialog.get_by_role("spinbutton", name="Denoise")
        denoise.fill("0.9")
        source = dialog.get_by_role("combobox", name="Source image")
        _ = source.select_option(image.id)
        denoise.fill("0.4")
        with browser_page.expect_response("**/chat/image-draft"):
            prompt.fill("Sunset")
        _refresh_chat_from_event(browser_page)
        dialog.get_by_role("button", name="Remove source").click()
        expect(denoise).to_have_value("0.9")
        dialog.get_by_role("button", name="Reset settings").click()
        _ = source.select_option(image.id)
        expect(denoise).to_have_value("0.4")


def test_paired_workflow_requires_replacing_an_unavailable_choice_after_switching(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    chat = browser_server.state.chats[0]
    image = _seed_source_image(browser_server)
    model = ModelRef(new_backend_id(), "Ink")
    sampler = WorkflowParameter("7.sampler", "Sampler", "euler", choices=("euler", "heun"))
    chat.image_draft = ImageDraft(model, "Landscape", 1, ((sampler.key, "obsolete"),))
    text = ModelChoice(workflow_key(model.backend_id, model.model_id), "Ink", workflow_parameters=(sampler,))
    edit = ModelChoice(
        text.key + " - Image to image",
        "Edit",
        workflow_parameters=(SOURCE_PARAMETER, replace(sampler, key="9.sampler")),
    )
    with patch("jouzetsu.web.view_models._image_workflows", return_value=(text, edit)):
        _open_chat_page(browser_page)
        dialog, _, _ = _open_image_prompt(browser_page)
        choice = dialog.get_by_role("combobox", name="Sampler")
        assert not choice.evaluate("select => select.checkValidity()")
        with browser_page.expect_response("**/chat/image-draft"):
            _ = dialog.get_by_role("combobox", name="Source image").select_option(image.id)
        assert not choice.evaluate("select => select.checkValidity()")
        assert chat.image_draft.parameters == (("9.sampler", "obsolete"),)
        _ = choice.select_option("heun")
        dialog.get_by_role("button", name="Remove source").click()
        expect(choice).to_have_value("heun")
        assert choice.evaluate("select => select.checkValidity()")


def test_workflow_dimensions_negative_prompt_and_source_are_draft_scoped(
    touch_browser_page: Page,
    browser_server: BrowserServer,
) -> None:
    page = touch_browser_page
    _ = _seed_gallery(browser_server, generated=True)
    chat = browser_server.state.chats[0]
    original = chat.messages[-1].images[0]
    parameters = (
        SOURCE_PARAMETER,
        WorkflowParameter(NEGATIVE_KEY, "Negative prompt", "blurry"),
        WorkflowParameter("8.value", "Canvas width", 1024, 64, 4096, 16, dimension="width"),
        WorkflowParameter("9.value", "Height", 1024, 64, 4096, 16, dimension="height"),
    )
    choice = replace(_image_choice("Edit"), workflow_parameters=parameters)
    text_choice = _image_choice("Text")
    with patch("jouzetsu.web.view_models._image_workflows", return_value=(choice, text_choice)):
        _open_chat_page(page)
        dialog, workflow, _ = _open_image_prompt(page, "Edit the scene")
        _ = workflow.select_option(choice.key)
        source = dialog.get_by_role("combobox", name="Source image")
        _ = source.select_option(original.id)
        preview = dialog.get_by_role("img", name="Source preview")
        expect(preview).to_have_attribute("src", f"/images/{original.id}?thumbnail=1")
        expand_negative = dialog.locator("summary").filter(has_text="Negative prompt")
        expect(expand_negative).to_contain_text("blurry")
        expand_negative.click()
        negative = dialog.get_by_role("textbox", name="Negative prompt")
        expect(negative).to_have_value("blurry")
        negative.fill("blur\nnoise")
        width = dialog.get_by_role("spinbutton", name="Canvas width")
        height = dialog.get_by_role("spinbutton", name="Height")
        expect(width).to_have_value("720")
        expect(height).to_have_value("1440")
        dialog.get_by_role("button", name="Match source size").click()
        expect(width).to_have_value("320")
        expect(height).to_have_value("640")
        dialog.get_by_role("button", name="Undo size change").click()
        _ = dialog.get_by_role("combobox", name="Apply aspect ratio").select_option("16:9")
        expect(width).to_have_value("1360")
        expect(height).to_have_value("768")
        dialog.get_by_role("button", name="Swap width and height").click()
        expect(width).to_have_value("768")
        expect(height).to_have_value("1360")
        with page.expect_response(lambda response: response.url.endswith(f"/chats/{chat.id}/images")) as upload:
            dialog.locator("[data-source-file]").set_input_files(
                {"name": "source.png", "mimeType": "image/png", "buffer": image_bytes(color="purple")}
            )
        assert upload.value.ok
        saved = chat.image_draft_source
        assert saved and saved.id != original.id and saved.name == "source.png"
        assert not chat.draft_images
        expect(preview).to_have_attribute("src", f"/images/{saved.id}?thumbnail=1")
        expect(width).to_have_value("1248")
        expect(height).to_have_value("832")
        expect(dialog).not_to_have_attribute("aria-busy", "true")
        page.reload()
        _ = _open_image_prompt(page)
        expect(source).to_have_value(saved.id)
        expand_negative.click()
        expect(negative).to_have_value("blur\nnoise")
        expect(width).to_have_value("1248")
        expect(height).to_have_value("832")
        expect(dialog.get_by_role("combobox", name="Apply aspect ratio")).to_have_value("3:2")
        dialog.get_by_role("button", name="Reset settings").click()
        expect(width).to_have_value("1024")
        expect(negative).to_have_value("blurry")
        expect(source).to_have_value(saved.id)
        with page.expect_response("**/chat/image-draft"):
            _ = workflow.select_option(label="Text")
        expect(source).not_to_be_visible()
        expect(negative).not_to_be_visible()
        assert dialog.locator("form[data-chat-mutation]").evaluate("form => !new FormData(form).has('source_id')")
        page.reload()
        _ = _open_image_prompt(page)
        expect(workflow).to_have_value(text_choice.key)
        _ = workflow.select_option(choice.key)
        expect(source).to_have_value(saved.id)
        with page.expect_response("**/chat/image-draft"):
            dialog.get_by_role("button", name="Remove source").click()
        expect(source).to_have_value("")
        assert chat.image_draft_source is None
        assert not browser_server.state.images.path_for(saved).exists()


def _canvas(name: str, step: int, maximum: int = 4096) -> ModelChoice:
    return replace(
        _image_choice(name),
        workflow_parameters=(
            WorkflowParameter("1.width", "Width", 1024, 64, maximum, step, dimension="width"),
            WorkflowParameter("1.height", "Height", 1024, 64, maximum, step, dimension="height"),
            SEED_PARAMETER,
        ),
    )


def _expect_size(dialog: Locator, width: int, height: int) -> None:
    for label, value in (("Width", width), ("Height", height)):
        field = dialog.get_by_role("spinbutton", name=label)
        expect(field).to_have_value(str(value))
        assert field.evaluate("input => input.checkValidity()")


def _select_and_save_workflow(workflow: Locator, choice: ModelChoice) -> None:
    with workflow.page.expect_response(
        lambda response: (
            response.url.endswith("/chat/image-draft")
            and parse_qs(response.request.post_data or "").get("workflow") == [choice.key]
        )
    ) as saved:
        _ = workflow.select_option(choice.key)
    assert saved.value.ok


def test_resolution_rounds_after_editing_and_saves_valid_pixels_only(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    page = browser_page
    with patch("jouzetsu.web.view_models._image_workflows", return_value=(_canvas("Sketch", 16),)):
        _open_chat_page(page)
        dialog, _, _ = _open_image_prompt(page)
        width = dialog.get_by_role("spinbutton", name="Width")
        seed = dialog.get_by_role("spinbutton", name="Seed")
        with page.expect_response("**/chat/image-draft"):
            width.fill("1000")
        expect(width).to_have_value("1000")
        draft = browser_server.state.chats[0].image_draft
        assert draft and dict(draft.parameters)["1.width"] == "1008"
        width.press("Tab")
        _expect_size(dialog, 1008, 1024)
        expect(dialog.get_by_role("group", name="Resolution")).to_contain_text("1000 → 1008")
        dialog.get_by_role("button", name="Undo size change").click()
        _expect_size(dialog, 1024, 1024)
        width.fill("10")
        width.fill("")
        width.press("Tab")
        _expect_size(dialog, 1024, 1024)
        width.fill("9999")
        width.press("Tab")
        _expect_size(dialog, 4096, 1024)
        width.fill("")
        dialog.get_by_role("button", name="Swap width and height").click()
        _expect_size(dialog, 1024, 4096)
        seed.fill("123")
        dialog.get_by_role("button", name="Reset resolution").click()
        _expect_size(dialog, 1024, 1024)
        expect(seed).to_have_value("123")
        page.route("**/chat/generate-image", lambda route: route.fulfill(status=409, body="Submission captured"))
        dialog.get_by_role("textbox", name="Image prompt").fill("Sunrise")
        _ = dialog.get_by_role("combobox", name="Apply aspect ratio").select_option("16:9")
        width.fill("1921")
        with page.expect_response("**/chat/generate-image") as submitted:
            width.press("Enter")
        body = parse_qs(submitted.value.request.post_data or "")
        assert body["parameter.1.width"] == ["1920"] and body["parameter.1.height"] == ["1088"]
        assert "locked_ratio" not in body
        width.fill("1919")
        width.press("Tab")
        _expect_size(dialog, 1920, 1088)
        _ = dialog.get_by_role("combobox", name="Apply aspect ratio").select_option("custom")
        dialog.get_by_role("textbox", name="Custom aspect ratio").fill("1:1")
        with page.expect_response("**/chat/generate-image") as submitted:
            dialog.get_by_role("button", name="Generate", exact=True).click()
        body = parse_qs(submitted.value.request.post_data or "")
        assert body["parameter.1.width"] == body["parameter.1.height"]
        _ = dialog.get_by_role("combobox", name="Apply aspect ratio").select_option("21:9")
        for entered, expected in (("408", (416, 176)), ("1064", (1072, 464))):
            width.fill(entered)
            width.press("Tab")
            _expect_size(dialog, *expected)


def test_ratio_lock_keeps_the_target_through_reload_and_workflow_changes(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    page = browser_page
    choices = (_canvas("Sketch", 8), _canvas("Paint", 32))
    with patch("jouzetsu.web.view_models._image_workflows", return_value=choices):
        _open_chat_page(page)
        dialog, workflow, _ = _open_image_prompt(page)
        aspect = dialog.get_by_role("combobox", name="Apply aspect ratio")
        presets = dialog.get_by_role("combobox", name="Resolution presets")
        lock = dialog.get_by_role("button", name="Lock aspect ratio")
        _ = aspect.select_option("16:9")
        _expect_size(dialog, 1368, 768)
        expect(lock).to_have_attribute("aria-pressed", "true")
        _ = presets.select_option("2")
        _expect_size(dialog, 1920, 1080)
        with page.expect_response(
            lambda response: (
                response.url.endswith("/chat/image-draft")
                and "parameter.1.height=1088" in (response.request.post_data or "")
            )
        ):
            _ = workflow.select_option(choices[1].key)
        _expect_size(dialog, 1920, 1088)
        draft = browser_server.state.chats[0].image_draft
        assert draft and draft.locked_ratio == AspectRatio(16, 9)
        _ = workflow.select_option(choices[0].key)
        _expect_size(dialog, 1920, 1080)
        with page.expect_response("**/chat/image-draft"):
            _ = workflow.select_option(choices[1].key)
        page.reload()
        _ = _open_image_prompt(page)
        expect(aspect).to_have_value("16:9")
        expect(lock).to_have_attribute("aria-pressed", "true")
        width = dialog.get_by_role("spinbutton", name="Width")
        width.fill("3072")
        width.press("Tab")
        _expect_size(dialog, 3072, 1728)
        dialog.get_by_role("button", name="Swap width and height").click()
        expect(aspect).to_have_value("9:16")
        lock.click()
        width.fill("512")
        width.press("Tab")
        _expect_size(dialog, 512, 3072)
        expect(lock).to_have_attribute("aria-pressed", "false")


def test_locked_size_fits_both_limits_and_returns_to_the_requested_size(browser_page: Page) -> None:
    small, large = _canvas("Small", 16, 1024), _canvas("Large", 8)
    with patch("jouzetsu.web.view_models._image_workflows", return_value=(large, small)):
        _open_chat_page(browser_page)
        dialog, workflow, _ = _open_image_prompt(browser_page)
        _ = dialog.get_by_role("combobox", name="Resolution presets").select_option("1920 × 1080")
        _ = workflow.select_option(small.key)
        _expect_size(dialog, 1024, 576)
        expect(dialog.get_by_role("combobox", name="Apply aspect ratio")).to_have_value("16:9")
        _ = workflow.select_option(large.key)
        _expect_size(dialog, 1920, 1080)


def test_ratio_lock_survives_reload_on_a_workflow_without_dimensions(browser_page: Page) -> None:
    canvas, plain = _canvas("Canvas", 16), _image_choice("Plain")
    with patch("jouzetsu.web.view_models._image_workflows", return_value=(canvas, plain)):
        _open_chat_page(browser_page)
        dialog, workflow, _ = _open_image_prompt(browser_page)
        dialog.get_by_role("button", name="16:9").click()
        _select_and_save_workflow(workflow, plain)
        browser_page.reload()
        _ = _open_image_prompt(browser_page)
        _ = workflow.select_option(canvas.key)
        expect(dialog.get_by_role("combobox", name="Apply aspect ratio")).to_have_value("16:9")
        _expect_size(dialog, 1360, 768)


def test_mobile_resolution_presets_paste_and_custom_ratio(touch_browser_page: Page) -> None:
    page = touch_browser_page
    with patch("jouzetsu.web.view_models._image_workflows", return_value=(_canvas("Canvas", 16),)):
        _open_chat_page(page)
        dialog, _, _ = _open_image_prompt(page)
        aspect = dialog.get_by_role("combobox", name="Apply aspect ratio")
        presets = dialog.get_by_role("combobox", name="Resolution presets")
        _ = presets.select_option("1920 × 1080")
        _expect_size(dialog, 1920, 1088)
        expect(aspect).to_have_value("16:9")
        page.set_viewport_size({"width": 320, "height": 640})
        assert dialog.locator("[data-dimension]:enabled").evaluate_all(
            "fields => fields.every(field => field.scrollWidth <= field.clientWidth)"
        )
        width = dialog.get_by_role("spinbutton", name="Width")
        for text in ("768x1280", " 769 × 1279 "):
            assert width.evaluate(
                """(field, text) => {
                    const clipboardData = new DataTransfer();
                    clipboardData.setData('text/plain', text);
                    const paste = new ClipboardEvent('paste', {bubbles: true, cancelable: true, clipboardData});
                    return !field.dispatchEvent(paste);
                }""",
                text,
            )
            _expect_size(dialog, 768, 1280)
        _ = aspect.select_option("custom")
        custom = dialog.get_by_role("textbox", name="Custom aspect ratio")
        custom.fill("3:0")
        custom.press("Enter")
        assert custom.evaluate("input => !input.checkValidity()")
        custom.fill("5:3")
        custom.press("Enter")
        _expect_size(dialog, 1280, 768)
        expect(custom).to_be_hidden()
        expect(aspect.locator("option:checked")).to_contain_text("5:3")
        assert dialog.evaluate("d => d.scrollWidth === d.clientWidth")
        expect(dialog.get_by_role("button", name="Generate", exact=True)).to_be_in_viewport(ratio=1)


def _paired_canvas() -> tuple[ModelChoice, ModelChoice]:
    text = _canvas("Sketch", 16)
    edit = replace(
        text, key=text.key + " - Image to image", workflow_parameters=(SOURCE_PARAMETER, *text.workflow_parameters)
    )
    return text, edit


def test_studio_uses_workflow_limits_and_reveals_invalid_collapsed_settings(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    page = browser_page
    canvas = _canvas("Sketch", 16)
    batch = WorkflowParameter("4.amount", "Copies", 1, 1, 5, 2, is_batch_size=True)
    extra = (
        WorkflowParameter("9.steps", "Steps", 20, 1, 50, 1),
        WorkflowParameter("9.cfg", "Guidance", 4.0, 0, 20, 0.5),
        WorkflowParameter("9.denoise", "Denoise", 0.5, 0, 1, 0.1),
    )
    sketch = replace(canvas, workflow_parameters=(batch, *extra, *canvas.workflow_parameters))
    with patch("jouzetsu.web.view_models._image_workflows", return_value=(sketch,)):
        _open_chat_page(page)
        dialog, _, _ = _open_image_prompt(page, "City")
        count = dialog.get_by_role("spinbutton", name="Copies")
        up = dialog.get_by_role("button", name="Increase copies")
        down = dialog.get_by_role("button", name="Decrease copies")
        expect(down).to_be_disabled()
        up.click()
        expect(count).to_have_value("3")
        up.click()
        expect(up).to_be_disabled()
        down.click()
        expect(count).to_have_value("3")
        count.fill("4.5")
        expect(up).to_be_enabled()
        up.click()
        expect(count).to_have_value("5")
        down.click()
        summary = dialog.locator("[data-sampling] summary")
        expect(summary).to_contain_text("Steps 20 · Guidance 4.0")
        steps = dialog.get_by_role("spinbutton", name="Steps")
        expect(steps).to_be_hidden()
        summary.click()
        steps.fill("51")
        summary.click()
        expect(summary).to_contain_text("Steps 51")
        dialog.get_by_role("button", name="Generate", exact=True).click()
        expect(steps).to_be_focused()
        with page.expect_response(
            lambda response: (
                response.url.endswith("/chat/image-draft") and "9.steps=17" in (response.request.post_data or "")
            )
        ):
            steps.fill("17")
        draft = browser_server.state.chats[0].image_draft
        assert draft and dict(draft.parameters)["4.amount"] == "3"
        dialog.get_by_role("button", name="Reset settings").click()
        expect(count).to_have_value("1")
        expect(down).to_be_disabled()
        expect(steps).to_have_value("20")


def _expect_frame(dialog: Locator, image: ImageAttachment, crop: ImageCrop | None) -> None:
    stage = dialog.locator("[data-crop-stage]").bounding_box()
    frame = dialog.locator("[data-crop-frame]").bounding_box()
    assert stage and frame
    expected = crop or ImageCrop(0, 0, image.width, image.height)
    assert frame["x"] - stage["x"] == pytest.approx(stage["width"] * expected.left / image.width, abs=0.1)
    assert frame["y"] - stage["y"] == pytest.approx(stage["height"] * expected.top / image.height, abs=0.1)
    assert frame["width"] == pytest.approx(stage["width"] * expected.width / image.width, abs=0.1)
    assert frame["height"] == pytest.approx(stage["height"] * expected.height / image.height, abs=0.1)
    value = dialog.locator("form[data-chat-mutation]").evaluate("form => new FormData(form).get('source_crop')")
    if crop is None:
        assert value is None
    else:
        assert value and ImageCrop(**json.loads(value)) == crop


def test_viewfinder_submits_only_the_visible_crop_and_restores_it_across_tabs(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    page = browser_page
    image = _seed_source_image(browser_server)
    with patch("jouzetsu.web.view_models._image_workflows", return_value=_paired_canvas()):
        _open_chat_page(page)
        page.route("**/chat/generate-image", lambda route: route.fulfill(status=409, body="Workflow changed"))
        other = page.context.new_page()
        other.goto(page.url)
        remote, _, _ = _open_image_prompt(other)
        dialog, _, _ = _open_image_prompt(page, "The harbour at dusk")
        _ = dialog.get_by_role("combobox", name="Source image").select_option(image.id)
        _expect_frame(dialog, image, None)
        square = dialog.get_by_role("button", name="1:1")
        square.click()
        expect(square).to_have_attribute("aria-pressed", "true")
        _expect_frame(dialog, image, ImageCrop(8, 0, 32, 32))
        zoom = dialog.get_by_role("slider", name="Zoom")
        zoom.evaluate("""slider => {
            for (let i = 0; i < 100; i++) {
                slider.stepUp();
                slider.dispatchEvent(new Event('input', { bubbles: true }));
            }
        }""")
        expect(zoom).to_have_value("2")
        _expect_frame(dialog, image, ImageCrop(16, 8, 16, 16))
        grid = dialog.get_by_role("button", name="Grid")
        grid.click()
        expect(grid).to_have_attribute("aria-pressed", "true")
        move = dialog.get_by_role("button", name="Move crop")
        move.press("Shift+ArrowRight")
        move.press("ArrowUp")
        selected = ImageCrop(26, 7, 16, 16)
        _expect_frame(dialog, image, selected)
        with page.expect_response("**/chat/generate-image") as submitted:
            dialog.get_by_role("button", name="Generate", exact=True).click()
        body = parse_qs(submitted.value.request.post_data or "")
        assert body["source_id"] == [image.id] and ImageCrop(**json.loads(body["source_crop"][0])) == selected
        draft = browser_server.state.chats[0].image_draft
        assert draft and draft.crop == selected and draft.source == image
        expect(remote.locator('[name="source_crop"]')).to_have_value(
            dialog.locator('[name="source_crop"]').input_value()
        )
        _expect_frame(remote, image, selected)
        other.close()
        page.reload()
        _ = _open_image_prompt(page)
        expect(zoom).to_have_value("2")
        _expect_frame(dialog, image, selected)
        dialog.get_by_role("button", name="Reset crop").click()
        _expect_frame(dialog, image, None)
        expect(zoom).to_have_value("1")
        expect(dialog.get_by_role("combobox", name="Apply aspect ratio")).to_have_value("3:2")


def test_viewfinder_lock_toggle_leaves_the_full_image_and_pixels_unchanged(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    image = _seed_source_image(browser_server, data=image_bytes(size=(960, 540)))
    with patch("jouzetsu.web.view_models._image_workflows", return_value=_paired_canvas()):
        _open_chat_page(browser_page)
        dialog, _, _ = _open_image_prompt(browser_page)
        _ = dialog.get_by_role("combobox", name="Source image").select_option(image.id)
        _expect_size(dialog, 1360, 768)
        _expect_frame(dialog, image, None)
        lock = dialog.get_by_role("button", name="Lock aspect ratio")
        for _ in range(2):
            lock.click()
            _expect_size(dialog, 1360, 768)
            _expect_frame(dialog, image, None)
        dialog.get_by_role("button", name="Undo size change").click()
        _expect_frame(dialog, image, None)


def test_viewfinder_can_crop_a_full_legacy_source_to_the_existing_output_shape(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    image = _seed_source_image(browser_server)
    model = ModelRef(new_backend_id(), "Sketch")
    edit = replace(_paired_canvas()[1], key=workflow_key(model.backend_id, model.model_id))
    browser_server.state.chats[0].image_draft = ImageDraft(model, "Landscape", 1, source=image)
    with patch("jouzetsu.web.view_models._image_workflows", return_value=(edit,)):
        _open_chat_page(browser_page)
        dialog, _, _ = _open_image_prompt(browser_page)
        _expect_frame(dialog, image, None)
        width = dialog.get_by_role("spinbutton", name="Width")
        width.fill("768")
        width.fill("")
        width.press("Tab")
        _expect_size(dialog, 1024, 1024)
        _expect_frame(dialog, image, None)
        dialog.get_by_role("button", name="1:1").click()
        _expect_frame(dialog, image, ImageCrop(8, 0, 32, 32))
        dialog.get_by_role("button", name="Undo size change").click()
        _expect_frame(dialog, image, None)
        dialog.get_by_role("slider", name="Zoom").fill("2")
        dialog.get_by_role("button", name="Move crop").press("ArrowRight")
        _expect_frame(dialog, image, ImageCrop(13, 8, 24, 16))
        dialog.get_by_role("button", name="1:1").click()
        dialog.get_by_role("button", name="Undo size change").click()
        _expect_frame(dialog, image, ImageCrop(13, 8, 24, 16))
        dialog.get_by_role("button", name="1:1").click()
        dialog.get_by_role("button", name="Move crop").press("ArrowRight")
        dialog.get_by_role("button", name="Undo size change").click()
        _expect_frame(dialog, image, ImageCrop(14, 8, 24, 16))


def test_viewfinder_touch_drag_clamps_to_edges_and_clears_on_source_change(
    touch_browser_page: Page, browser_server: BrowserServer
) -> None:
    page = touch_browser_page
    page.set_viewport_size({"width": 320, "height": 640})
    image = _seed_source_image(browser_server)
    with patch("jouzetsu.web.view_models._image_workflows", return_value=_paired_canvas()):
        _open_chat_page(page)
        dialog, _, _ = _open_image_prompt(page)
        _ = dialog.get_by_role("combobox", name="Source image").select_option(image.id)
        dialog.get_by_role("slider", name="Zoom").fill("2")
        _expect_frame(dialog, image, ImageCrop(12, 8, 24, 16))
        stage = dialog.locator("[data-crop-stage]")
        stage.scroll_into_view_if_needed()
        bounds = stage.bounding_box()
        assert bounds
        session = page.context.new_cdp_session(page)
        x, y = bounds["x"], bounds["y"]
        _dispatch_touch(session, "touchStart", x + bounds["width"] / 2, y + bounds["height"] / 2)
        _dispatch_touch(session, "touchMove", x + 3, y + 5)
        _dispatch_touch(session, "touchEnd")
        _expect_frame(dialog, image, ImageCrop(0, 0, 24, 16))
        assert dialog.locator(".jouzetsu-image-studio").evaluate("el => el.scrollWidth === el.clientWidth")
        expect(dialog.get_by_role("button", name="Generate", exact=True)).to_be_in_viewport(ratio=1)
        with page.expect_response("**/chats/*/images"):
            dialog.locator("[data-source-file]").set_input_files(
                {"name": "new.png", "mimeType": "image/png", "buffer": image_bytes(size=(35, 57))}
            )
        expect(dialog).not_to_have_attribute("aria-busy", "true")
        saved = browser_server.state.chats[0].image_draft
        assert saved and saved.source and saved.crop is None
        _expect_frame(dialog, saved.source, None)
        dialog.get_by_role("button", name="9:16").click()
        dialog.get_by_role("button", name="Remove source").click()
        expect(stage).to_be_hidden()
        assert dialog.locator("form[data-chat-mutation]").evaluate("form => !new FormData(form).has('source_crop')")


def test_source_matching_carries_the_edited_size_back_to_text(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    image = _seed_source_image(browser_server)
    with patch("jouzetsu.web.view_models._image_workflows", return_value=_paired_canvas()):
        _open_chat_page(browser_page)
        dialog, _, _ = _open_image_prompt(browser_page)
        _ = dialog.get_by_role("combobox", name="Source image").select_option(image.id)
        _expect_size(dialog, 1248, 832)
        aspect = dialog.get_by_role("combobox", name="Apply aspect ratio")
        expect(aspect).to_have_value("3:2")
        _ = aspect.select_option("1:1")
        dialog.get_by_role("button", name="Match source ratio").click()
        _expect_size(dialog, 1248, 832)
        dialog.get_by_role("button", name="Match source size").click()
        _expect_size(dialog, 96, 64)
        _expect_frame(dialog, image, None)
        dialog.get_by_role("button", name="Undo size change").click()
        _ = aspect.select_option("9:16")
        dialog.get_by_role("button", name="Remove source").click()
        _expect_size(dialog, 768, 1360)
        expect(aspect).to_have_value("9:16")
        expect(dialog.get_by_role("button", name="Undo size change")).to_be_disabled()


_AREA_PARAMETER: Final = WorkflowParameter("5.megapixels", "Area", 1.0, 0.25, 4.0, 0.05, source_scale_step=32)


def _megapixel_workflows(pixels: WorkflowParameter = _AREA_PARAMETER) -> tuple[ModelChoice, ModelChoice]:
    text = _canvas("Sketch", 32)
    edit = replace(text, key=text.key + " - Image to image", workflow_parameters=(SOURCE_PARAMETER, pixels))
    return text, edit


def _scale_workflow() -> ModelChoice:
    return replace(_image_choice("Scale"), workflow_parameters=(SOURCE_PARAMETER, _AREA_PARAMETER))


def test_viewfinder_keeps_the_selection_when_workflows_follow_or_ignore_the_source(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    page = browser_page
    image = _seed_source_image(browser_server)
    text, edit = _paired_canvas()
    scale = _scale_workflow()
    plain = _image_choice("Plain")
    with patch("jouzetsu.web.view_models._image_workflows", return_value=(text, edit, scale, plain)):
        _open_chat_page(page)
        dialog, workflow, _ = _open_image_prompt(page, "Landscape")
        _ = dialog.get_by_role("combobox", name="Source image").select_option(image.id)
        dialog.get_by_role("button", name="1:1").click()
        dialog.get_by_role("button", name="Move crop").press("ArrowRight")
        selected = ImageCrop(9, 0, 32, 32)
        _expect_frame(dialog, image, selected)
        _ = workflow.select_option(scale.key)
        _expect_frame(dialog, image, selected)
        expect(dialog.get_by_role("group", name="Resolution")).to_contain_text("1024 × 1024")
        _select_and_save_workflow(workflow, plain)
        saved = browser_server.state.chats[0].image_draft
        assert saved and saved.source == image and saved.crop == selected
        form = dialog.locator("form[data-chat-mutation]")
        assert form.evaluate("form => !new FormData(form).has('source_crop')")
        assert form.evaluate("form => !new FormData(form).has('source_id')")
        expect(dialog.get_by_role("img", name="Source preview")).to_be_hidden()
        _select_and_save_workflow(workflow, scale)
        page.reload()
        _ = _open_image_prompt(page)
        _expect_frame(dialog, image, selected)
        expect(dialog.get_by_role("group", name="Resolution")).to_contain_text("1024 × 1024")
        _ = workflow.select_option(label=text.label)
        _expect_frame(dialog, image, selected)
        _expect_size(dialog, 1024, 1024)


def test_viewfinder_retains_exact_ratio_through_rounded_crops_and_source_scaling(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    page = browser_page
    image = _seed_source_image(browser_server)
    text, edit = _paired_canvas()
    scale = _scale_workflow()
    with patch("jouzetsu.web.view_models._image_workflows", return_value=(text, edit, scale)):
        _open_chat_page(page)
        dialog, workflow, _ = _open_image_prompt(page)
        _ = dialog.get_by_role("combobox", name="Source image").select_option(image.id)
        dialog.get_by_role("button", name="16:9").click()
        _select_and_save_workflow(workflow, scale)
        with page.expect_response("**/chat/image-draft"):
            dialog.get_by_role("slider", name="Zoom").fill("2")
        crop = ImageCrop(12, 9, 24, 14)
        _expect_frame(dialog, image, crop)
        draft = browser_server.state.chats[0].image_draft
        assert draft and draft.locked_ratio == AspectRatio(16, 9)
        page.reload()
        _ = _open_image_prompt(page)
        _ = workflow.select_option(label=text.label)
        expect(dialog.get_by_role("combobox", name="Apply aspect ratio")).to_have_value("16:9")
        _expect_frame(dialog, image, crop)
        _ = workflow.select_option(scale.key)
        dialog.get_by_role("button", name="Reset settings").click()
        _expect_frame(dialog, image, None)
        _ = workflow.select_option(label=text.label)
        expect(dialog.get_by_role("combobox", name="Apply aspect ratio")).to_have_value("3:2")


def test_source_megapixel_rounding_uses_the_full_decimal_step_range(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    image = _seed_source_image(browser_server)
    choices = _megapixel_workflows(replace(_AREA_PARAMETER, minimum=1.0, maximum=1.15))
    with patch("jouzetsu.web.view_models._image_workflows", return_value=choices):
        _open_chat_page(browser_page)
        dialog, _, _ = _open_image_prompt(browser_page)
        _ = dialog.get_by_role("combobox", name="Source image").select_option(image.id)
        area = dialog.get_by_role("spinbutton", name="Area")
        for requested, rounded in (("1.025", "1.05"), ("9", "1.15")):
            area.fill(requested)
            area.press("Tab")
            expect(area).to_have_value(rounded)
            assert area.evaluate("input => input.checkValidity()")


def test_source_scaling_matches_comfyui_and_blocks_zero_pixel_edges(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    image = _seed_source_image(browser_server)
    pixels = replace(_AREA_PARAMETER, minimum=1 / 128, step=1 / 128, source_scale_step=256)
    with patch("jouzetsu.web.view_models._image_workflows", return_value=_megapixel_workflows(pixels)):
        _open_chat_page(browser_page)
        dialog, _, _ = _open_image_prompt(browser_page)
        _ = dialog.get_by_role("combobox", name="Source image").select_option(image.id)
        area = dialog.get_by_role("spinbutton", name="Area")
        area.fill("0.015625")
        assert not area.evaluate("input => input.checkValidity()")
        area.fill("0.5859375")
        assert area.evaluate("input => input.checkValidity()")
        expect(dialog.get_by_role("group", name="Resolution")).to_contain_text("1024 × 512")


def test_source_megapixels_translate_to_the_text_grid(browser_page: Page, browser_server: BrowserServer) -> None:
    image = _seed_source_image(browser_server)
    with patch("jouzetsu.web.view_models._image_workflows", return_value=_megapixel_workflows()):
        _open_chat_page(browser_page)
        dialog, _, _ = _open_image_prompt(browser_page)
        _ = dialog.get_by_role("combobox", name="Source image").select_option(image.id)
        expect(dialog.get_by_role("combobox", name="Apply aspect ratio")).to_be_hidden()
        area = dialog.get_by_role("spinbutton", name="Area")
        area.fill("0.34")
        area.press("Tab")
        expect(area).to_have_value("0.35")
        area.fill("1.52")
        area.press("Tab")
        expect(area).to_have_value("1.5")
        expect(dialog.get_by_role("group", name="Resolution")).to_contain_text("1536 × 1024")
        dialog.get_by_role("slider", name="Zoom").fill("2")
        _expect_frame(dialog, image, ImageCrop(12, 8, 24, 16))
        dialog.get_by_role("button", name="Remove source").click()
        _expect_size(dialog, 1536, 1024)


def test_reattaching_a_source_supersedes_legacy_unoriented_dimensions(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    page = browser_page
    chat = browser_server.state.chats[0]
    data = image_bytes()
    original = browser_server.state.images.store(data, "source.png")
    legacy = replace(original, width=original.height, height=original.width)
    chat.messages.append(Message(role="user", content="Original", images=(legacy,)))
    chat.draft_images = (legacy,)
    with patch("jouzetsu.web.view_models._image_workflows", return_value=_paired_canvas()):
        _open_chat_page(page)
        dialog, _, _ = _open_image_prompt(page)
        with page.expect_response("**/chats/*/images"):
            dialog.locator("[data-source-file]").set_input_files(
                {"name": original.name, "mimeType": "image/png", "buffer": data}
            )
        expect(dialog).not_to_have_attribute("aria-busy", "true")
        _expect_size(dialog, 1248, 832)
        assert chat.image_draft_source == original
        page.reload()
        _ = _open_image_prompt(page)
        dialog.get_by_role("button", name="1:1").click()
        _expect_frame(dialog, original, ImageCrop(8, 0, 32, 32))


def test_invalid_upload_dimensions_leave_the_text_workflow_intact(browser_page: Page) -> None:
    page = browser_page
    with patch("jouzetsu.web.view_models._image_workflows", return_value=_paired_canvas()):
        _open_chat_page(page)
        dialog, workflow, _ = _open_image_prompt(page)
        original = workflow.input_value()
        invalid = {"draft_revision": 1, "source_id": "invalid", "width": "48", "height": 32}
        page.route("**/chats/*/images", lambda route: route.fulfill(json=invalid), times=1)
        dialog.locator("[data-source-file]").set_input_files(
            {"name": "picture.png", "mimeType": "image/png", "buffer": image_bytes()}
        )
        expect(dialog.get_by_role("alert")).to_have_text("The server did not confirm the source image.")
        expect(dialog).not_to_have_attribute("aria-busy", "true")
        expect(workflow).to_have_value(original)
        expect(dialog.locator('select[name="source_id"]')).to_have_value("")
        _expect_size(dialog, 1024, 1024)


def _close_during_source_save(dialog: Locator, *, saving_prompt: bool) -> Route:
    page = dialog.page
    pending: list[Route] = []
    path = "**/chat/image-draft" if saving_prompt else "**/chats/*/images"
    page.route(path, lambda route: pending.append(route), times=1)
    with page.expect_request(path):
        if saving_prompt:
            dialog.get_by_role("textbox", name="Image prompt").fill("Before upload")
        dialog.locator("[data-source-file]").set_input_files(
            {"name": "photo.png", "mimeType": "image/png", "buffer": image_bytes()}
        )
    page.keyboard.press("Escape")
    expect(dialog).to_be_hidden()
    return pending[0]


@pytest.mark.parametrize("leave_during", [None, "prompt", "upload"])
def test_closing_studio_during_upload_keeps_the_source_size(
    browser_page: Page, browser_server: BrowserServer, leave_during: Literal["prompt", "upload"] | None
) -> None:
    page = browser_page
    chat = browser_server.state.chats[0]
    with patch("jouzetsu.web.view_models._image_workflows", return_value=_paired_canvas()):
        _expose_event_source(page)
        _open_chat_page(page)
        dialog, _, _ = _open_image_prompt(page)
        pending = _close_during_source_save(dialog, saving_prompt=leave_during == "prompt")
        _refresh_chat_from_event(page)
        if leave_during:
            page.get_by_test_id("open-nav-button").click()
            page.get_by_role("link", name="Jouzetsu home", exact=True).click(no_wait_after=True)
            _wait_for_animation_frames(page)
            expect(page).to_have_url(f"{browser_server.base_url}/chats/{chat.id}")
        if leave_during == "prompt":
            uploads: list[Route] = []
            page.route("**/chats/*/images", lambda route: uploads.append(route), times=1)
            with page.expect_request("**/chats/*/images"):
                pending.continue_()
            _wait_for_animation_frames(page)
            pending = uploads[0]
        with page.expect_response("**/chat/image-draft") as saved:
            pending.continue_()
        assert saved.value.ok
        if leave_during:
            expect(page.get_by_test_id("launch-chats-link")).to_be_visible()
            page.goto(f"/chats/{chat.id}")
        _ = _open_image_prompt(page)
        _expect_size(dialog, 1248, 832)
        expect(dialog.get_by_role("combobox", name="Apply aspect ratio")).to_have_value("3:2")
        expect(dialog).not_to_contain_text("Saving image")
        assert chat.image_draft and chat.image_draft.locked_ratio == AspectRatio(3, 2)


def test_failed_prompt_save_before_upload_leaves_closed_studio_ready_for_retry(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    page = browser_page
    with patch("jouzetsu.web.view_models._image_workflows", return_value=_paired_canvas()):
        _open_chat_page(page)
        dialog, _, prompt = _open_image_prompt(page)
        pending = _close_during_source_save(dialog, saving_prompt=True)
        pending.fulfill(status=503)
        expect(page.locator("#notice-area")).to_contain_text("Could not save")
        _ = _open_image_prompt(page)
        expect(dialog).not_to_contain_text("Saving image")
        expect(prompt).to_have_value("Before upload")
        with page.expect_response("**/chat/image-draft") as saved:
            page.keyboard.press("Escape")
        assert saved.value.ok
        draft = browser_server.state.chats[0].image_draft
        assert draft and draft.prompt == "Before upload" and draft.source is None


def test_source_upload_keeps_local_settings_when_refresh_beats_acknowledgement(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    page = browser_page
    chat = browser_server.state.chats[0]
    text, edit = _megapixel_workflows()
    guidance = WorkflowParameter("4.cfg", "Guidance", 4.0, 0, 20, 0.5)
    text = replace(text, workflow_parameters=(*text.workflow_parameters, guidance))
    with patch("jouzetsu.web.view_models._image_workflows", return_value=(text, edit)):
        _open_chat_page(page)
        dialog, _, _ = _open_image_prompt(page)
        with page.expect_response("**/chat/image-draft"):
            dialog.get_by_role("spinbutton", name="Guidance").fill("6")
        with page.expect_response("**/chat/image-draft"):
            _ = dialog.get_by_role("combobox", name="Resolution presets").select_option("2")
        expect(dialog).to_have_attribute("data-image-draft-revision", "2")
        _hold_next_response(page, f"/chats/{chat.id}/images")
        dialog.locator("[data-source-file]").set_input_files(
            {"name": "picture.png", "mimeType": "image/png", "buffer": image_bytes()}
        )
        page.wait_for_function("() => Boolean(window.releaseResponse)")
        expect(dialog).to_have_attribute("data-image-draft-revision", "3")
        page.evaluate("window.releaseResponse()")
        expect(dialog).not_to_have_attribute("aria-busy", "true")
        expect(dialog.get_by_role("spinbutton", name="Area")).to_have_value("2")
        assert chat.image_draft and dict(chat.image_draft.parameters) == {"5.megapixels": "2"}
        dialog.get_by_role("button", name="Remove source").click()
        expect(dialog.get_by_role("spinbutton", name="Guidance")).to_have_value("6")


def test_source_upload_acknowledgement_keeps_a_newer_remote_crop(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    page = browser_page
    chat = browser_server.state.chats[0]
    with patch("jouzetsu.web.view_models._image_workflows", return_value=_paired_canvas()):
        _open_chat_page(page)
        other = page.context.new_page()
        other.goto(page.url)
        remote, _, _ = _open_image_prompt(other)
        dialog, _, _ = _open_image_prompt(page)
        _hold_next_response(page, f"/chats/{chat.id}/images")
        dialog.locator("[data-source-file]").set_input_files(
            {"name": "source.png", "mimeType": "image/png", "buffer": image_bytes()}
        )
        page.wait_for_function("() => Boolean(window.releaseResponse)")
        expect(remote.get_by_role("slider", name="Zoom")).to_be_visible()
        remote.get_by_role("button", name="1:1").click()
        expect(dialog).to_have_attribute("data-image-draft-revision", "2")
        page.evaluate("window.releaseResponse()")
        expect(dialog).not_to_have_attribute("aria-busy", "true")
        assert chat.image_draft_source
        _expect_frame(dialog, chat.image_draft_source, ImageCrop(8, 0, 32, 32))
        other.close()


def test_resolution_lock_syncs_independently_of_dimensions(browser_page: Page) -> None:
    with patch("jouzetsu.web.view_models._image_workflows", return_value=(_canvas("Canvas", 16),)):
        _open_chat_page(browser_page)
        other = browser_page.context.new_page()
        _open_chat_page(other)
        dialog, _, _ = _open_image_prompt(browser_page)
        remote, _, _ = _open_image_prompt(other)
        lock = dialog.get_by_role("button", name="Lock aspect ratio")
        remote_lock = remote.get_by_role("button", name="Lock aspect ratio")
        lock.click()
        expect(remote_lock).to_have_attribute("aria-pressed", "true")
        remote_lock.click()
        expect(lock).to_have_attribute("aria-pressed", "false")
        _expect_size(dialog, 1024, 1024)
        other.close()


def test_aspect_presets_respect_asymmetric_limits_and_unaligned_maxima(browser_page: Page) -> None:
    choice = replace(
        _image_choice("Panorama"),
        workflow_parameters=(
            WorkflowParameter("1.width", "Width", 1024, 768, 1280, 64, dimension="width"),
            WorkflowParameter("1.height", "Height", 512, 256, 780, 128, dimension="height"),
        ),
    )
    with patch("jouzetsu.web.view_models._image_workflows", return_value=(choice,)):
        _open_chat_page(browser_page)
        dialog, _, _ = _open_image_prompt(browser_page)
        ratio = dialog.get_by_role("combobox", name="Apply aspect ratio")
        expect(ratio.locator('option[value="3:4"]')).to_be_disabled()
        _ = ratio.select_option("1:1")
        expect(dialog.get_by_role("spinbutton", name="Width")).to_have_value("768")
        expect(dialog.get_by_role("spinbutton", name="Height")).to_have_value("768")


def test_saved_parameter_edit_does_not_change_the_workflow_step_base(browser_page: Page) -> None:
    strength = WorkflowParameter("5.strength", "Strength", 1.0, step=0.25)
    choice = replace(_image_choice("Ink"), workflow_parameters=(strength,))
    with patch("jouzetsu.web.view_models._image_workflows", return_value=(choice,)):
        _open_chat_page(browser_page)
        dialog, _, _ = _open_image_prompt(browser_page)
        field = dialog.get_by_role("spinbutton", name="Strength")
        field.fill("1.1")
        assert field.evaluate("input => input.validity.stepMismatch")
        expect(dialog).to_have_attribute("data-image-draft-revision", "1")
        browser_page.reload()
        _ = _open_image_prompt(browser_page)
        expect(field).to_have_value("1.1")
        assert field.evaluate("input => input.validity.stepMismatch")
        field.fill("1.25")
        assert field.evaluate("input => input.checkValidity()")


def test_changed_workflow_requires_a_valid_choice_before_generation(browser_page: Page) -> None:
    sampler = WorkflowParameter("7.sampler_name", "Sampler", "euler", choices=("euler", "heun"))
    choice = replace(_image_choice("Ink"), workflow_parameters=(sampler,))
    with patch("jouzetsu.web.view_models._image_workflows", return_value=(choice,)) as available:
        _open_chat_page(browser_page)
        dialog, _, prompt = _open_image_prompt(browser_page, "Keep my prompt")
        field = dialog.get_by_role("combobox", name="Sampler")
        with browser_page.expect_response(
            lambda response: response.url.endswith("/chat/image-draft") and "heun" in (response.request.post_data or "")
        ):
            _ = field.select_option("heun")
            browser_page.keyboard.press("Escape")
        updated = replace(sampler, choices=("euler", "dpmpp_2m"))
        available.return_value = (replace(choice, workflow_parameters=(updated,)),)
        browser_page.reload()
        _ = _open_image_prompt(browser_page)
        expect(field).to_have_value("")
        assert not field.evaluate("select => select.checkValidity()")
        with browser_page.expect_response("**/chat/image-draft"):
            prompt.fill("Another edit")
        available.return_value = (choice,)
        browser_page.reload()
        _ = _open_image_prompt(browser_page)
        expect(field).to_have_value("heun")
        dialog.get_by_role("button", name="Reset settings").click()
        expect(field).to_have_value("euler")
        assert field.evaluate("select => select.checkValidity()")
        expect(prompt).to_have_value("Another edit")


def test_image_dialog_restores_latest_generation_per_chat(browser_page: Page, browser_server: BrowserServer) -> None:
    chat = browser_server.state.chats[0]
    image = browser_server.state.images.store(image_bytes(), "result.png")
    text = '\nPaint "red" & </textarea>\nflowers  '
    workflows = (ModelRef(new_backend_id(), "Sketch: ink"), ModelRef(new_backend_id(), "Sketch: ink"))
    choices = tuple(
        ModelChoice(workflow_key(model.backend_id, model.model_id), f"Studio {index} / Ink")
        for index, model in enumerate(workflows)
    )
    for model, prompt in zip(workflows, ("Earlier prompt", text), strict=True):
        chat.messages.append(
            Message(
                role="assistant",
                content=prompt,
                images=(image,),
                attributions=(GenerationAttribution(model, "Old studio name", "Ink"),),
            )
        )
    chat.messages.append(Message(role="user", content="A later upload", images=(image,)))
    _ = chat.add_message("assistant", "A later reply")

    with patch("jouzetsu.web.view_models._image_workflows", return_value=choices) as available:
        _open_chat_page(browser_page)
        first_url = browser_page.url
        dialog, workflow, field = _open_image_prompt(browser_page)
        expect(workflow).to_have_value(choices[1].key)
        expect(field).to_have_value(text)
        field.fill("")
        browser_page.keyboard.press("Escape")
        browser_page.get_by_test_id("open-nav-button").click()
        with browser_page.expect_navigation(wait_until="load"):
            browser_page.get_by_test_id("new-chat-button").click()
        expect(browser_page).not_to_have_url(first_url)
        _ = _open_image_prompt(browser_page)
        expect(workflow).to_have_value(choices[0].key)
        expect(field).to_have_value("")

        available.return_value = choices[:1]
        browser_page.goto(first_url)
        _ = _open_image_prompt(browser_page)
        expect(workflow).to_have_value("")
        expect(field).to_have_value("")
        assert not workflow.evaluate("select => select.checkValidity()")
        field.fill("Waiting for my workflow")
        expect(dialog).to_have_attribute("data-image-draft-revision", "2")
        available.return_value = choices
        browser_page.reload()
        _ = _open_image_prompt(browser_page)
        expect(workflow).to_have_value(choices[1].key)
        expect(field).to_have_value("Waiting for my workflow")


def test_conflicting_image_edit_stays_local_across_chat_draft_refresh(browser_page: Page) -> None:
    with patch("jouzetsu.web.view_models._image_workflows", return_value=(_image_choice("Ink"),)):
        _open_chat_page(browser_page)
        browser_page.route("**/chat/image-draft", lambda route: route.fulfill(status=409))
        dialog, _, prompt = _open_image_prompt(browser_page, "Keep this edit")
        expect(dialog.get_by_role("alert")).to_contain_text("Draft changed elsewhere")
        browser_page.keyboard.press("Escape")
        with browser_page.expect_response("**/fragments/chat/composer?*"):
            browser_page.get_by_test_id("message-input").fill("Independent text")
        _ = _open_image_prompt(browser_page)
        expect(prompt).to_have_value("Keep this edit")


def test_image_prompt_survives_shared_draft_refresh_and_rejected_submission(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    choices = (_image_choice("Landscape"), _image_choice("Portrait"))
    with patch("jouzetsu.web.view_models._image_workflows", return_value=choices):
        _open_chat_page(browser_page)
        browser_page.route("**/chat/generate-image", lambda route: route.fulfill(status=409, body="Workflow changed"))
        draft = browser_page.get_by_test_id("message-input")
        draft.fill("My chat draft")
        dialog, workflow, prompt = _open_image_prompt(browser_page, "Watercolour", keyboard=True)
        assert prompt.evaluate("""input => {
            const files = new DataTransfer();
            files.items.add(new File(['example'], 'photo.png', {type: 'image/png'}));
            const options = {bubbles: true, cancelable: true};
            const paste = new ClipboardEvent('paste', {...options, clipboardData: files});
            const drag = new DragEvent('dragover', {...options, dataTransfer: files});
            const drop = new DragEvent('drop', {...options, dataTransfer: files});
            return input.dispatchEvent(paste) && !input.dispatchEvent(drag)
                && files.dropEffect === 'none' && !input.dispatchEvent(drop);
        }""")
        _ = workflow.select_option(label="Portrait")
        browser_page.wait_for_function("() => document.getElementById('chat-fragment').dataset.draftRevision === '1'")
        dialog.get_by_role("button", name="Generate", exact=True).click()
        expect(dialog.get_by_role("alert")).to_have_text("Workflow changed")
        expect(workflow).to_have_value(choices[1].key)
        expect(prompt).to_have_value("Watercolour")
        browser_page.keyboard.press("Escape")
        expect(dialog).not_to_be_visible()
        expect(draft).to_have_value("My chat draft")
        assert browser_server.state.chats[0].draft == "My chat draft"
        assert not browser_server.state.chats[0].draft_images
        assert not browser_server.client.requests


def test_image_prompt_survives_chat_deletion_in_another_tab(browser_page: Page) -> None:
    with patch("jouzetsu.web.view_models._image_workflows", return_value=(_image_choice("Landscape"),)):
        _open_chat_page(browser_page)
        dialog, _, prompt = _open_image_prompt(browser_page, "Keep this prompt")
        _delete_current_chat_in_background(browser_page)
        expect(dialog.get_by_role("alert")).to_contain_text("chat was deleted")
        expect(prompt).to_have_value("Keep this prompt")
        expect(dialog.get_by_role("button", name="Generate", exact=True)).to_be_disabled()


def test_image_prompt_survives_another_tab_generating_and_refreshing_workflows(
    browser_page: Page, response_gates: ResponseGates
) -> None:
    with patch("jouzetsu.web.view_models._image_workflows", return_value=(_image_choice("Old"),)) as choices:
        _open_chat_page(browser_page)
        other = browser_page.context.new_page()
        other.goto(browser_page.url)
        dialog, workflow, prompt = _open_image_prompt(browser_page, "Keep this prompt")
        submit = dialog.get_by_role("button", name="Generate", exact=True)
        other.get_by_test_id("message-input").fill("A separate request")
        other.get_by_test_id("send-message-button").click()
        expect(submit).to_be_disabled()
        choices.return_value = (_image_choice("New"),)
        response_gates.first_token.set()
        response_gates.response.set()
        response_gates.completion.set()
        expect(submit).to_be_enabled()
        expect(prompt).to_have_value("Keep this prompt")
        expect(workflow).to_have_value("")
        _ = workflow.select_option(label="New")
        expect(dialog.locator('input[name="revision"]')).to_have_value(
            browser_page.locator("#chat-fragment").get_attribute("data-revision") or ""
        )
        other.close()


@pytest.mark.parametrize("viewport_width", [960, 390])
def test_composer_menu_supports_keyboard_images_and_send_only(
    browser_page: Page,
    browser_server: BrowserServer,
    tmp_path: Path,
    viewport_width: int,
) -> None:
    browser_page.set_viewport_size({"width": viewport_width, "height": 844})
    _open_chat_page(browser_page)
    toggle = browser_page.get_by_test_id("composer-menu-toggle")
    menu = browser_page.locator("[data-composer-menu]")
    send_only = browser_page.get_by_test_id("send-only-button")
    expect(send_only).not_to_be_visible()
    toggle.press("Enter")
    expect(send_only).to_be_visible()
    expect(send_only).to_be_disabled()
    expect(menu.locator("[data-send-only] + .jouzetsu-composer-memory-actions button")).to_have_text(
        ["Free VRAM", "Unload"]
    )
    browser_page.keyboard.press("Tab")
    expect(browser_page.get_by_test_id("quick-templates-toggle")).to_be_focused()
    expect(menu.locator(":scope > .jouzetsu-composer-menu-options > :last-child [data-image-picker]")).to_be_visible()
    browser_page.keyboard.press("Escape")
    expect(send_only).not_to_be_visible()
    expect(toggle).to_be_focused()
    toggle.click()
    browser_page.get_by_test_id("message-input").click()
    expect(send_only).not_to_be_visible()
    toggle.click()
    browser_page.evaluate("window.openComposerMenu = document.querySelector('[data-composer-menu]')")
    browser_page.get_by_test_id("message-input").fill("Save this with an image")
    browser_page.wait_for_function("() => document.getElementById('chat-fragment').dataset.draftRevision === '1'")
    expect(menu).to_have_js_property("open", True)
    assert browser_page.evaluate("openComposerMenu === document.querySelector('[data-composer-menu]')")
    expect(send_only).to_be_enabled()
    assert browser_page.locator(".jouzetsu-composer-menu-options").evaluate("""menu => {
        const bounds = menu.getBoundingClientRect();
        return bounds.left >= 0 && bounds.right <= innerWidth && bounds.top >= 0 && bounds.bottom <= innerHeight;
    }""")
    _ = browser_page.screenshot(path=str(tmp_path / "composer-menu.png"))
    with browser_page.expect_file_chooser() as picker:
        browser_page.get_by_test_id("add-images-button").click()
    picker.value.set_files({"name": "menu.png", "mimeType": "image/png", "buffer": image_bytes()})
    expect(menu).to_have_js_property("open", False)
    expect(browser_page.get_by_test_id("remove-draft-image")).to_have_count(1)
    expect(browser_page.get_by_test_id("message-input")).to_have_value("Save this with an image")
    _send_only(browser_page)
    expect(browser_page.get_by_test_id("message-input")).to_have_value("")
    expect(menu).to_have_js_property("open", False)
    expect(browser_page.locator(_MESSAGE_SELECTOR)).to_have_count(1)
    message = browser_server.state.chats[0].messages[0]
    assert message.content == "Save this with an image"
    assert len(message.images) == 1
    assert not browser_server.client.requests


@pytest.mark.parametrize("viewport_width", [390, 960])
@pytest.mark.parametrize("existing", ["", "Existing draft", "Existing draft\n"])
def test_quick_templates_insert_from_the_message_actions_menu(
    browser_page: Page,
    browser_server: BrowserServer,
    viewport_width: int,
    existing: str,
) -> None:
    browser_page.set_viewport_size({"width": viewport_width, "height": 844})
    _open_chat_page(browser_page)
    prompt = browser_server.state.config.ui.starter_prompts[0]
    input_field = browser_page.get_by_test_id("message-input")
    input_field.fill(existing)
    browser_page.get_by_test_id("composer-menu-toggle").press("Enter")
    templates = browser_page.get_by_role("group", name="Quick templates", exact=True)
    expect(templates).not_to_be_visible()
    browser_page.get_by_test_id("quick-templates-toggle").press("Enter")
    expect(templates).to_be_visible()
    expect(browser_page.locator(".jouzetsu-composer-footer [data-suggestion]")).to_have_count(0)
    templates.get_by_role("button", name=prompt.label, exact=True).press("Enter")
    separator = "\n" if existing and not existing.endswith("\n") else ""
    expect(input_field).to_have_value(existing + separator + prompt.content)
    expect(input_field).to_be_focused()
    expect(browser_page.locator("[data-composer-menu]")).to_have_js_property("open", False)
    assert not browser_server.state.chats[0].messages
    assert not browser_server.client.requests


def test_quick_template_menu_scrolls_within_a_short_mobile_viewport(
    touch_browser_page: Page, browser_server: BrowserServer
) -> None:
    browser_server.state.config.ui.starter_prompts = [
        StarterPrompt(f"Template {index}", f"Content {index}") for index in range(20)
    ]
    page = touch_browser_page
    page.set_viewport_size({"width": 390, "height": 360})
    _open_chat_page(page)
    page.get_by_test_id("composer-menu-toggle").tap()
    page.get_by_test_id("quick-templates-toggle").tap()
    _wait_for_animation_frames(page)
    options = page.locator(".jouzetsu-composer-menu-options")
    bounds = options.bounding_box()
    assert bounds
    assert bounds["y"] >= 0
    assert bounds["y"] + bounds["height"] <= 360
    assert options.evaluate("element => element.scrollHeight > element.clientHeight")
    last = page.get_by_test_id("composer-suggestion-19")
    last.scroll_into_view_if_needed()
    last.tap()
    expect(page.get_by_test_id("message-input")).to_have_value("Content 19")


@pytest.mark.parametrize("viewport_width", [960, 390])
def test_saved_approval_phrase_can_be_revealed_edited_and_cleared(
    browser_page: Page,
    browser_server: BrowserServer,
    tmp_path: Path,
    viewport_width: int,
) -> None:
    original = 'Test phrase with & "quotes"'
    browser_server.state.config.access.approval_phrase = original
    browser_page.set_viewport_size({"width": viewport_width, "height": 844})
    browser_page.goto("/")
    _open_homepage_utility(browser_page, "access-settings-button")
    phrase = browser_page.get_by_label("Approval phrase", exact=True)
    expect(phrase).to_have_value(original)
    expect(phrase).to_have_attribute("type", "password")
    show = browser_page.get_by_role("button", name="Show approval phrase", exact=True)
    expect(show).to_be_visible()
    browser_page.evaluate("() => document.fonts.ready")
    _wait_for_animation_frames(browser_page)
    control_id = show.get_attribute("aria-controls")
    assert control_id
    browser_page.wait_for_function(
        """controlId => {
        const input = document.getElementById(controlId);
        const button = input?.parentElement?.querySelector('[data-password-toggle]');
        if (!(input instanceof HTMLInputElement) || !(button instanceof HTMLButtonElement)) return false;
        const field = input.getBoundingClientRect();
        const toggle = button.getBoundingClientRect();
        return toggle.left >= field.left && toggle.right <= field.right
            && toggle.top >= field.top && toggle.bottom <= field.bottom;
    }""",
        arg=control_id,
    )
    _ = browser_page.screenshot(path=str(tmp_path / "approval-phrase-control.png"))
    show.click()
    expect(phrase).to_have_attribute("type", "text")
    expect(phrase).to_have_value(original)
    replacement = "Changed approval phrase"
    phrase.fill(replacement)
    browser_page.keyboard.press("Tab")
    hide = browser_page.get_by_role("button", name="Hide approval phrase", exact=True)
    expect(hide).to_be_focused()
    hide.press("Enter")
    expect(phrase).to_have_attribute("type", "password")
    expect(phrase).to_have_value(replacement)
    assert browser_server.state.config.access.approval_phrase == original
    with browser_page.expect_navigation(wait_until="load"):
        browser_page.get_by_role("button", name="Save phrase", exact=True).click()
    expect(phrase).to_have_value(replacement)
    expect(phrase).to_have_attribute("type", "password")
    store = ConfigStore.for_paths(browser_server.state.config.paths)
    assert store.load().access.approval_phrase == replacement
    with browser_page.expect_navigation(wait_until="load"):
        browser_page.get_by_role("button", name="Save phrase", exact=True).click()
    expect(phrase).to_have_value(replacement)
    assert browser_server.state.config.access.approval_phrase == replacement
    phrase.fill("")
    with browser_page.expect_navigation(wait_until="load"):
        browser_page.get_by_role("button", name="Save phrase", exact=True).click()
    expect(phrase).to_have_value("")
    assert store.load().access.approval_phrase == ""


def test_composer_menu_keeps_image_upload_available_during_generation(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    gate = _configure_paused_streaming_response(browser_server)
    try:
        _open_chat_page(browser_page)
        browser_page.get_by_test_id("message-input").fill("Generate a reply")
        browser_page.get_by_test_id("send-message-button").click()
        expect(browser_page.locator("article.is-streaming")).to_be_visible()
        browser_page.get_by_test_id("composer-menu-toggle").click()
        expect(browser_page.get_by_test_id("send-only-button")).not_to_be_visible()
        with browser_page.expect_file_chooser() as picker:
            browser_page.get_by_test_id("add-images-button").click()
        picker.value.set_files({"name": "next.png", "mimeType": "image/png", "buffer": image_bytes()})
        expect(browser_page.get_by_test_id("remove-draft-image")).to_have_count(1)
        expect(browser_page.get_by_test_id("stop-generation-button")).to_be_enabled()
        assert len(browser_server.client.requests) == 1
        assert not browser_server.client.requests[0].messages[-1].images
    finally:
        gate.set()


def test_image_picker_survives_generation_finishing(browser_page: Page, browser_server: BrowserServer) -> None:
    gate = _configure_paused_streaming_response(browser_server)
    try:
        _open_chat_page(browser_page)
        browser_page.get_by_test_id("message-input").fill("Generate a reply")
        browser_page.get_by_test_id("send-message-button").click()
        expect(browser_page.locator("article.is-streaming")).to_be_visible()
        browser_page.get_by_test_id("composer-menu-toggle").click()
        with browser_page.expect_file_chooser() as picker:
            browser_page.get_by_test_id("add-images-button").click()
        gate.set()
        expect(browser_page.get_by_test_id("send-message-button")).to_be_visible()
        picker.value.set_files({"name": "next.png", "mimeType": "image/png", "buffer": image_bytes()})
        expect(browser_page.get_by_test_id("remove-draft-image")).to_have_count(1)
        assert len(browser_server.client.requests) == 1
        assert not browser_server.client.requests[0].messages[-1].images
    finally:
        gate.set()


def _rendered_css_colour(page: Page, variable: str) -> str:
    """Resolve a theme variable to the browser's computed colour representation."""

    return cast(
        str,
        page.evaluate(
            """variable => {
            const reference = document.createElement('span');
            reference.style.color = `var(${variable})`;
            document.body.append(reference);
            const colour = getComputedStyle(reference).color;
            reference.remove();
            return colour;
        }""",
            variable,
        ),
    )


def _expect_message_action_colour(page: Page, marker: str, action: MessageAction, style: MessageActionStyle) -> None:
    field = action.color_field.replace("_", "-") if style is MessageActionStyle.SEMANTIC else "message-actions"
    expected = _rendered_css_colour(page, f"--jouzetsu-app-{field}")
    button = page.get_by_test_id(marker)
    expect(button).to_have_css("color", expected)
    icons = button.locator("svg").all()
    assert icons
    for icon in icons:
        expect(icon).to_have_css("fill", expected)
    button.hover()
    for icon in icons:
        expect(icon).to_have_css("fill", expected)
    button.focus()
    for icon in icons:
        expect(icon).to_have_css("fill", expected)


def _expect_icons_painted(page: Page) -> None:
    """Wait for actual external SVG artwork, rather than just its empty container."""

    _ = page.wait_for_function("""() => {
        const icons = [...document.querySelectorAll('.jouzetsu-svg-icon')]
            .filter(icon => icon.getClientRects().length);
        return icons.length > 0 && icons.every(icon => {
            const bounds = icon.getBBox();
            return bounds.width > 0 && bounds.height > 0;
        });
    }""")


def _set_browser_models(server: BrowserServer, models: tuple[RegisteredModel, ...]) -> None:
    configuration = server.state.config.backends
    backend = configuration.backends[0]
    server.state.config.backends = replace(configuration, backends=(replace(backend, models=models),))
    server.client.descriptors = tuple(model.descriptor for model in models)


@pytest.mark.parametrize("viewport_width", [960, 390])
def test_reasoning_control_updates_chat_profile(
    browser_page: Page, browser_server: BrowserServer, viewport_width: int
) -> None:
    from jouzetsu.backend_models import BackendKind, ModelManagementSettings

    browser_page.set_viewport_size({"width": viewport_width, "height": 844})
    state = browser_server.state
    configuration = state.config.backends
    backend = configuration.backends[0]
    model = backend.models[0]
    model = replace(
        model,
        descriptor=replace(
            model.descriptor,
            capabilities=ModelCapabilities(reasoning=True, reasoning_options=("off", "on")),
        ),
    )
    configured = replace(
        backend,
        kind=BackendKind.LM_STUDIO,
        model_management=ModelManagementSettings(),
        models=(model, *backend.models[1:]),
    )
    state.config.backends = replace(configuration, backends=(configured,))
    _open_chat_page(browser_page)
    toggle = browser_page.get_by_test_id("reasoning-level-toggle")
    expect(toggle).to_have_attribute("data-reasoning-state", "automatic")
    expect(toggle).to_have_attribute("aria-label", "Reasoning level: Model default (Automatic)")
    reasoning_menu = browser_page.locator('[data-composer-submenu="reasoning"]')
    actions_menu = browser_page.locator("[data-composer-menu]")
    expect(toggle).not_to_be_visible()
    browser_page.get_by_test_id("composer-menu-toggle").click()
    toggle.click()
    expect(reasoning_menu).to_have_js_property("open", True)
    browser_page.evaluate("""window.reasoningMenu = document.querySelector('[data-composer-submenu="reasoning"]')""")
    browser_page.get_by_test_id("message-input").fill("Draft updated while the menu is open")
    browser_page.wait_for_function("() => document.getElementById('chat-fragment').dataset.draftRevision === '1'")
    expect(reasoning_menu).to_have_js_property("open", True)
    assert browser_page.evaluate(
        """window.reasoningMenu === document.querySelector('[data-composer-submenu="reasoning"]')"""
    )
    expect(actions_menu).to_have_js_property("open", True)
    browser_page.get_by_test_id("message-input").click()
    expect(reasoning_menu).to_have_js_property("open", False)
    browser_page.get_by_test_id("composer-menu-toggle").click()
    toggle.click()
    browser_page.get_by_test_id("quick-templates-toggle").click()
    expect(reasoning_menu).to_have_js_property("open", False)
    expect(actions_menu).to_have_js_property("open", True)
    toggle.click()
    expect(browser_page.locator('[data-composer-submenu="templates"]')).to_have_js_property("open", False)
    expect(actions_menu).to_have_js_property("open", True)
    expect(reasoning_menu).to_have_js_property("open", True)
    browser_page.keyboard.press("Escape")
    expect(reasoning_menu).to_have_js_property("open", False)
    expect(toggle).to_be_focused()
    expect(actions_menu).to_have_js_property("open", True)
    browser_page.keyboard.press("Escape")
    expect(actions_menu).to_have_js_property("open", False)
    expect(browser_page.get_by_test_id("composer-menu-toggle")).to_be_focused()
    browser_page.get_by_test_id("composer-menu-toggle").click()
    toggle.click()
    model_default = browser_page.get_by_role("button", name="Model default", exact=True)
    expect(model_default).to_have_attribute("aria-pressed", "true")
    with browser_page.expect_response("**/chat/reasoning-level") as response:
        browser_page.get_by_role("button", name="Off", exact=True).press("Enter")
    assert response.value.ok
    expect(toggle).to_have_attribute("data-reasoning-state", "off")
    expect(toggle).to_have_attribute("aria-label", "Reasoning level: Off")
    expect(actions_menu).to_have_js_property("open", False)
    expect(browser_page.get_by_test_id("composer-menu-toggle")).to_be_focused()
    assert (
        toggle.locator(".jouzetsu-reasoning-icon").evaluate("element => getComputedStyle(element, '::after').width")
        == "22px"
    )
    expect(browser_page.locator("#chat-fragment")).to_have_attribute("data-revision", str(state.chats[0].revision))
    profile = state.chats[0].inference.selected_profile
    assert profile is not None and profile.reasoning == "off"
    browser_page.reload()
    browser_page.get_by_test_id("composer-menu-toggle").click()
    browser_page.get_by_test_id("reasoning-level-toggle").click()
    off = browser_page.get_by_role("button", name="Off", exact=True)
    expect(off).to_have_attribute("aria-pressed", "true")
    expect(browser_page.get_by_role("button", name="Model default", exact=True)).to_have_attribute(
        "aria-pressed", "false"
    )
    with browser_page.expect_response("**/chat/reasoning-level") as on_response:
        browser_page.get_by_role("button", name="On", exact=True).click()
    assert on_response.value.ok
    expect(toggle).to_have_attribute("data-reasoning-state", "on")
    expect(toggle).to_have_attribute("aria-label", "Reasoning level: On")
    browser_page.get_by_test_id("open-settings-button").click()
    browser_page.get_by_test_id("active-chat-model").click()
    with browser_page.expect_response("**/chat/model") as changed:
        browser_page.locator('#active-chat-model-options [data-model-value="text-model"]').click()
    assert changed.value.ok
    profile = state.chats[0].inference.selected_profile
    assert profile is not None and profile.reasoning == "model_default"
    expect(browser_page.get_by_test_id("reasoning-level-toggle")).to_have_count(0)
    _open_utility_page(browser_page, "/backends")
    browser_page.get_by_role("button", name="Configure Browser test model", exact=True).click()
    model_form = browser_page.locator(f'#backend-{configured.id} form[action$="/alias"]').filter(
        has=browser_page.locator('input[name="model_id"][value="browser-test-model"]')
    )
    model_form.locator('select[name="reasoning_default"]').select_option("on")
    with browser_page.expect_response(f"**/settings/backends/{configured.id}/alias") as saved:
        model_form.get_by_role("button", name="Save model").click()
    assert saved.value.ok
    assert state.config.backends.backend(configured.id).model("browser-test-model").reasoning_default == "on"


@pytest.mark.parametrize("automatic_loading", [True, False])
def test_lmstudio_responses_transport_can_be_selected_and_saved(
    browser_page: Page, browser_server: BrowserServer, automatic_loading: bool
) -> None:
    from jouzetsu.backend_models import (
        BackendKind,
        LMStudioTransport,
        ModelManagementSettings,
    )

    state = browser_server.state
    configuration = state.config.backends
    original = configuration.backends[0]
    backend = replace(
        original,
        kind=BackendKind.LM_STUDIO,
        model_management=ModelManagementSettings(automatic_loading=automatic_loading),
    )
    state.config.backends = replace(configuration, backends=(backend,))
    _open_utility_page(browser_page, "/backends")
    browser_page.locator(f"#backend-settings-{backend.id} > summary").click()
    form = browser_page.locator(f'form[action="/settings/backends/{backend.id}/save"]')
    expect(form.locator('[name="automatic_loading"]')).to_have_count(0)
    select = form.locator('select[name="lmstudio_transport"]')
    help_text = form.locator("[data-backend-responses-help]")
    expect(select).to_have_value("chat_completions")
    expect(help_text).to_be_hidden()
    select.select_option("responses")
    expect(help_text).to_be_visible()
    with browser_page.expect_response(f"**/settings/backends/{backend.id}/save") as saved:
        form.get_by_role("button", name="Save backend").click()
    assert saved.value.ok
    assert state.config.backends.backend(backend.id).lmstudio_transport is LMStudioTransport.RESPONSES
    assert (
        ConfigStore.for_paths(state.config.paths).load().backends.backend(backend.id).lmstudio_transport
        is LMStudioTransport.RESPONSES
    )
    saved_backend = ConfigStore.for_paths(state.config.paths).load().backends.backend(backend.id)
    assert saved_backend.model_management is not None
    assert saved_backend.model_management.automatic_loading is automatic_loading


def test_comfyui_queue_refreshes_only_while_visible(
    browser_page: Page, browser_server: BrowserServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    from jouzetsu.backend_protocol import QueueJob

    _configure_comfyui_backend(browser_server)
    jobs = AsyncMock(
        return_value=(
            QueueJob("external", running=True, priority=0, submitted_at=1700000000),
            *(QueueJob(f"waiting-{i}", running=False, priority=i) for i in range(1, 16)),
        )
    )
    monkeypatch.setattr(browser_server.client, "queue_jobs", jobs, raising=False)
    page = browser_page
    page.clock.install()
    _open_utility_page(page, "/backends")
    queue = page.locator("[data-queue-url]")
    toggle = queue.locator("summary")
    page.clock.fast_forward(5000)
    jobs.assert_not_awaited()
    toggle.click()
    expect(queue).to_contain_text("1 running · 15 pending")
    expect(queue.get_by_role("listitem").first).to_contain_text("external")
    expect(queue.locator("[data-queue-timestamp]")).to_have_text(re.compile(r"2023-11-\d+ .*"))
    listing = queue.get_by_role("list")
    with page.expect_response("**/queue") as unchanged:
        page.clock.fast_forward(5000)
    assert unchanged.value.status == 304
    listing.evaluate("list => list.scrollTop = 100")
    _refresh_utility_in_background(page)
    assert listing.evaluate("list => list.scrollTop") == 100
    listing.focus()
    jobs.return_value = jobs.return_value[:-1]
    page.clock.fast_forward(5000)
    expect(queue).to_contain_text("1 running · 14 pending")
    expect(listing).to_be_focused()
    assert listing.evaluate("list => list.scrollTop") == 100
    jobs.side_effect = BackendError(BackendErrorCategory.OFFLINE, "The backend is unreachable.")
    page.clock.fast_forward(5000)
    expect(queue).to_contain_text("Queue unavailable. The backend is unreachable.")
    page.get_by_role("tab", name="+ New Backend").click()
    calls = jobs.await_count
    page.clock.fast_forward(5000)
    assert jobs.await_count == calls
    jobs.side_effect = None
    jobs.return_value = ()
    page.go_back()
    expect(queue).to_contain_text("Queue is empty.")
    toggle.click()
    calls = jobs.await_count
    page.clock.fast_forward(5000)
    assert jobs.await_count == calls


def test_ollama_backend_can_be_added(browser_page: Page, browser_server: BrowserServer) -> None:
    from jouzetsu.backend_models import BackendKind

    _open_utility_page(browser_page, "/backends?tab=new")
    form = browser_page.get_by_test_id("add-backend-form")
    form.locator('[name="name"]').fill("Ollama")
    form.locator('[name="kind"]').select_option("ollama")
    form.locator('[name="base_url"]').fill("http://127.0.0.1:11434")
    with browser_page.expect_navigation():
        form.get_by_role("button", name="Add backend").click()
    backend = next(item for item in browser_server.state.config.backends.backends if item.name == "Ollama")
    assert backend.kind is BackendKind.OLLAMA
    assert (
        ConfigStore.for_paths(browser_server.state.config.paths).load().backends.backend(backend.id).base_url
        == "http://127.0.0.1:11434"
    )
    browser_page.get_by_test_id(f"backends-settings-{backend.id}-tab").click()
    browser_page.locator(f"#backend-settings-{backend.id} > summary").click()
    settings = browser_page.locator(f'form[action="/settings/backends/{backend.id}/save"]')
    settings.locator('[name="ollama_idle_unload_minutes"]').fill("12")
    with browser_page.expect_response(f"**/settings/backends/{backend.id}/save") as saved:
        settings.get_by_role("button", name="Save backend").click()
    assert saved.value.ok
    assert (
        ConfigStore.for_paths(browser_server.state.config.paths)
        .load()
        .backends.backend(backend.id)
        .ollama_idle_unload_minutes
        == 12
    )


def test_strata_backend_authentication_can_be_added_and_cleared(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    from jouzetsu.backend_models import BackendKind

    label = "API key environment variable (optional)"
    _open_utility_page(browser_page, "/backends?tab=new")
    form = browser_page.get_by_test_id("add-backend-form")
    form.get_by_role("textbox", name="Name", exact=True).fill("Strata")
    form.get_by_role("combobox", name="Backend type", exact=True).select_option("strata")
    form.get_by_role("textbox", name="API base URL", exact=True).fill("http://localhost:18090/v1")
    key = form.get_by_role("textbox", name=label, exact=True)
    expect(key).to_have_attribute("aria-describedby", "new-backend-api-key-help")
    key.fill("STRATA_TEST_KEY")
    with browser_page.expect_navigation():
        form.get_by_role("button", name="Add backend").click()
    backend = next(item for item in browser_server.state.config.backends.backends if item.name == "Strata")
    assert backend.kind is BackendKind.STRATA and backend.api_key_env == "STRATA_TEST_KEY"
    browser_page.get_by_test_id(f"backends-settings-{backend.id}-tab").click()
    browser_page.locator(f"#backend-settings-{backend.id} > summary").click()
    settings = browser_page.locator(f'form[action="/settings/backends/{backend.id}/save"]')
    key = settings.get_by_role("textbox", name=label, exact=True)
    expect(key).to_have_value("STRATA_TEST_KEY")
    expect(key).to_have_attribute("aria-describedby", f"backend-{backend.id}-api-key-help")
    key.fill("")
    with browser_page.expect_response(f"**/settings/backends/{backend.id}/save") as saved:
        settings.get_by_role("button", name="Save backend").click()
    assert saved.value.ok
    stored = ConfigStore.for_paths(browser_server.state.config.paths).load().backends.backend(backend.id)
    assert stored.api_key_env is None
    assert stored.model_management is not None


@pytest.mark.parametrize("viewport_width", [960, 390])
def test_model_download_progress_survives_page_navigation_and_dirty_forms(
    browser_page: Page,
    browser_server: BrowserServer,
    monkeypatch: pytest.MonkeyPatch,
    viewport_width: int,
    tmp_path: Path,
) -> None:
    class Downloads:
        def __init__(self) -> None:
            self.complete = Event()
            self.advance = Event()
            self.requests: list[ModelDownloadRequest] = []

        @property
        def supports_download_cancellation(self) -> bool:
            return True

        async def download_model(self, request: ModelDownloadRequest) -> AsyncGenerator[DownloadProgress]:
            self.requests.append(request)
            yield DownloadProgress(DownloadPhase.DOWNLOADING, 512 * 1024**2, 2 * 1024**3)
            while not self.advance.is_set() and not self.complete.is_set():
                await asyncio.sleep(0.02)
            yield DownloadProgress(DownloadPhase.DOWNLOADING, 1024**3, 2 * 1024**3)
            while not self.complete.is_set():
                await asyncio.sleep(0.02)
            yield DownloadProgress(DownloadPhase.COMPLETED, 2 * 1024**3, 2 * 1024**3)

    downloads = Downloads()

    def provider(_: BrowserTestBackend) -> ModelDownloads:
        return downloads

    catalog = HuggingFaceModel("owner/model-GGUF", (GGUFVariant("Q4_K_M", 1024**3), GGUFVariant("Q8_0", 2 * 1024**3)))
    other_catalog = HuggingFaceModel("owner-model/GGUF", (GGUFVariant("Q5_K_M", 1024**3),))
    remote_catalog = HuggingFaceModel(
        "other/model-GGUF", (GGUFVariant("Q6_K", 1024**3), GGUFVariant("Q8_0", 2 * 1024**3))
    )
    monkeypatch.setattr(BrowserTestBackend, "model_downloads", property(provider))
    monkeypatch.setattr(
        "jouzetsu.inference.inspect_huggingface_model", AsyncMock(side_effect=(catalog, remote_catalog, other_catalog))
    )
    monkeypatch.setattr("jouzetsu.inference._DOWNLOAD_UPDATE_SECONDS", 0)
    browser_page.set_viewport_size({"width": viewport_width, "height": 844})
    backend = browser_server.state.config.backends.backends[0]
    try:
        _open_utility_page(browser_page, "/backends")
        browser_page.get_by_text("Download model from Hugging Face", exact=True).click()
        source = browser_page.get_by_role("textbox", name="Hugging Face repository")
        source.fill("https://huggingface.co/owner/model-GGUF")
        with browser_page.expect_response("**/inspect-download") as checked:
            browser_page.get_by_role("button", name="Check repository", exact=True).click()
        assert checked.value.ok
        quantization = browser_page.get_by_role("combobox", name="Quantization", exact=True)
        expect(quantization).to_have_value("Q4_K_M")
        expect(quantization.locator('option[value="Q8_0"]')).to_have_text("Q8_0 · 2.0 GiB")
        quantization.select_option("Q8_0")
        with browser_page.expect_response("**/download-model") as started:
            browser_page.get_by_role("button", name="Download model", exact=True).click()
        assert started.value.ok
        status = browser_page.get_by_test_id("model-download-status")
        expect(status.locator("[data-download-phase]")).to_have_attribute("data-download-phase", "downloading")
        expect(status.get_by_role("progressbar")).to_have_attribute("value", str(512 * 1024**2))
        expect(status.get_by_role("button", name="Cancel download")).to_be_visible()
        expect(quantization).to_have_value("Q8_0")
        browser_page.get_by_role("link", name="Jouzetsu home", exact=True).click()
        _open_homepage_utility(browser_page, "backends-button")
        expect(status).to_be_visible()
        browser_page.get_by_text("Download model from Hugging Face", exact=True).click()
        source.fill(other_catalog.repository)
        fragment_requests: list[str] = []
        browser_page.on(
            "request", lambda request: fragment_requests.append(request.url) if "/fragments/" in request.url else None
        )
        downloads.advance.set()
        expect(status.get_by_role("progressbar")).to_have_attribute("value", str(1024**3))
        assert fragment_requests and all("/fragments/backends" in url for url in fragment_requests)
        browser_page.screenshot(path=str(tmp_path / "downloads.png"))
        downloads.complete.set()
        expect(status.locator("[data-download-phase]")).to_have_attribute("data-download-phase", "completed")
        expect(source).to_have_value(other_catalog.repository)
        expect(browser_page.get_by_role("button", name="Download model", exact=True)).to_be_enabled()
        assert downloads.requests == [ModelDownloadRequest(catalog.repository, "Q8_0")]
        assert browser_server.state.inference.model_download(backend.id) is not None
        assert browser_page.locator("#backends-settings").evaluate(
            "element => element.scrollWidth <= element.clientWidth"
        )
        token = browser_page.locator("[data-csrf-token]").get_attribute("data-csrf-token")
        assert token is not None
        remote_lookup = browser_page.request.post(
            f"/settings/backends/{backend.id}/inspect-download",
            headers={"X-Jouzetsu-CSRF": token, "HX-Request": "true"},
            form={"repository": remote_catalog.repository, "backend_fingerprint": backend_fingerprint(backend)},
        )
        assert remote_lookup.ok
        expect(quantization).to_have_value("Q6_K")
        expect(source).to_have_value(other_catalog.repository)
        quantization.select_option("Q8_0")
        with browser_page.expect_response("**/inspect-download") as rechecked:
            browser_page.get_by_role("button", name="Check repository", exact=True).click()
        assert rechecked.value.ok
        expect(quantization).to_have_value("Q5_K_M")
        expect(source).to_have_value(other_catalog.repository)
    finally:
        downloads.complete.set()


@pytest.mark.parametrize("viewport_width", [960, 390])
@pytest.mark.parametrize("remote_check", [False, True])
def test_incompatible_repository_check_clears_dirty_download_selection(
    browser_page: Page,
    browser_server: BrowserServer,
    monkeypatch: pytest.MonkeyPatch,
    viewport_width: int,
    remote_check: bool,
    tmp_path: Path,
) -> None:
    class Downloads:
        @property
        def supports_download_cancellation(self) -> bool:
            return True

        def download_model(self, _: ModelDownloadRequest) -> AsyncGenerator[DownloadProgress]:
            raise AssertionError("An incompatible repository must not start a download")

    catalog = HuggingFaceModel("owner/model-GGUF", (GGUFVariant("Q4_K_M", 1024**3), GGUFVariant("Q8_0", 2 * 1024**3)))
    incompatible = "owner/Strata-model"

    async def inspect(source: str) -> HuggingFaceModel:
        if source == catalog.repository:
            return catalog
        return parse_huggingface_model(
            source, {"private": False, "gated": False, "gguf": {"architecture": "strata-ple"}}
        )

    downloads = Downloads()
    monkeypatch.setattr(BrowserTestBackend, "model_downloads", property(lambda _: downloads))
    monkeypatch.setattr("jouzetsu.inference.inspect_huggingface_model", inspect)
    if not remote_check:
        browser_page.add_init_script("delete window.EventSource;")
    browser_page.set_viewport_size({"width": viewport_width, "height": 844})
    _open_utility_page(browser_page, "/backends")
    browser_page.get_by_text("Download model from Hugging Face", exact=True).click()
    source = browser_page.get_by_role("textbox", name="Hugging Face repository")
    source.fill(catalog.repository)
    with browser_page.expect_response("**/inspect-download") as checked:
        browser_page.get_by_role("button", name="Check repository", exact=True).click()
    assert checked.value.ok
    link = browser_page.get_by_role("link", name="Read the model card and requirements")
    expect(link).to_have_attribute("href", f"https://huggingface.co/{catalog.repository}")
    quantization = browser_page.get_by_role("combobox", name="Quantization", exact=True)
    quantization.select_option("Q8_0")
    source.fill(incompatible)
    backend = browser_server.state.config.backends.backends[0]
    token = browser_page.locator("[data-csrf-token]").get_attribute("data-csrf-token")
    assert token is not None

    def remote_inspect(repository: str) -> int:
        return browser_page.request.post(
            f"/settings/backends/{backend.id}/inspect-download",
            headers={"X-Jouzetsu-CSRF": token, "HX-Request": "true"},
            form={"repository": repository, "backend_fingerprint": backend_fingerprint(backend)},
        ).status

    if remote_check:
        assert remote_inspect(incompatible) == 400
    else:
        with browser_page.expect_response("**/inspect-download") as rejected:
            browser_page.get_by_role("button", name="Check repository", exact=True).click()
        assert rejected.value.status == 400
        expect(browser_page.get_by_role("alert")).to_contain_text("Strata runtime package")
    expect(quantization).to_have_count(0)
    expect(browser_page.get_by_role("button", name="Download model", exact=True)).to_have_count(0)
    expect(source).to_have_value(incompatible)
    browser_page.screenshot(path=str(tmp_path / "incompatible-download.png"))
    source.fill(catalog.repository)
    with browser_page.expect_response("**/inspect-download") as rechecked:
        browser_page.get_by_role("button", name="Check repository", exact=True).click()
    assert rechecked.value.ok
    expect(quantization).to_have_value("Q4_K_M")
    expect(browser_page.get_by_role("button", name="Download model", exact=True)).to_be_enabled()
    quantization.select_option("Q8_0")
    source.fill("owner/unsaved-repository")
    catalog = replace(catalog, variants=(GGUFVariant("Q5_K_M", 1024**3),))
    assert remote_inspect(catalog.repository) == 200
    if not remote_check:
        with browser_page.expect_response("**/download-model") as stale:
            browser_page.get_by_role("button", name="Download model", exact=True).click()
        assert stale.value.status == 409
    expect(quantization).to_have_value("Q5_K_M")
    expect(source).to_have_value("owner/unsaved-repository")


def test_ollama_model_management_controls_are_visible(browser_page: Page, browser_server: BrowserServer) -> None:
    from jouzetsu.backend_models import BackendKind

    state = browser_server.state
    config = state.config.backends
    backend = replace(config.backends[0], kind=BackendKind.OLLAMA)
    state.config.backends = replace(config, backends=(backend,))
    _open_utility_page(browser_page, "/backends")
    browser_page.get_by_role("button", name="Configure Browser test model", exact=True).click()
    model_form = browser_page.locator("dialog[data-model-dialog][open]")
    expect(model_form.get_by_text("Load state unknown")).to_be_visible()
    expect(model_form.get_by_role("button", name="Load", exact=True)).to_be_visible()
    expect(model_form.get_by_role("button", name="Unload", exact=True)).to_be_visible()


def test_unknown_reasoning_capabilities_do_not_erase_model_default(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    from jouzetsu.backend_models import BackendKind, ModelManagementSettings

    state = browser_server.state
    configuration = state.config.backends
    backend = configuration.backends[0]
    model = replace(backend.models[0], reasoning_default="on")
    configured = replace(
        backend,
        kind=BackendKind.LM_STUDIO,
        model_management=ModelManagementSettings(),
        models=(model, *backend.models[1:]),
    )
    state.config.backends = replace(configuration, backends=(configured,))
    _open_utility_page(browser_page, "/backends")
    browser_page.get_by_role("button", name="Configure Browser test model", exact=True).click()
    form = browser_page.locator(f'#backend-{backend.id} form[action$="/alias"]').filter(
        has=browser_page.locator('input[name="model_id"][value="browser-test-model"]')
    )
    expect(form.locator('select[name="reasoning_default"]')).to_have_value("on")
    expect(form).to_contain_text("previous reasoning default is unavailable")
    form.locator('input[name="alias"]').fill("New alias")
    with browser_page.expect_response(f"**/settings/backends/{backend.id}/alias") as response:
        form.get_by_role("button", name="Save model").click()
    assert response.value.ok
    assert state.config.backends.backend(backend.id).model("browser-test-model").reasoning_default == "on"


@pytest.mark.parametrize("viewport_width", [390, 1280])
@pytest.mark.parametrize("dark_mode", [False, True])
def test_capability_badges_render_and_follow_the_selected_model(
    browser_page: Page,
    browser_server: BrowserServer,
    tmp_path: Path,
    viewport_width: int,
    dark_mode: bool,
) -> None:
    state = browser_server.state
    state.config.ui.dark_mode = dark_mode
    backend = state.config.backends.backends[0]
    supported = ModelCapabilities(True, True, True)
    models = tuple(
        replace(
            model,
            descriptor=replace(
                model.descriptor,
                capabilities=supported if index == 0 else ModelCapabilities(False, False, None),
            ),
        )
        for index, model in enumerate(backend.models)
    )
    _set_browser_models(browser_server, models)
    browser_page.set_viewport_size({"width": viewport_width, "height": 844})
    _open_chat_page(browser_page)
    browser_page.get_by_test_id("open-settings-button").click()
    picker = browser_page.get_by_test_id("active-chat-model")
    capabilities = picker.locator(".jouzetsu-model-capabilities")
    for label in ("Vision supported", "Tool use supported", "Reasoning supported"):
        expect(capabilities.get_by_role("img", name=label, exact=True)).to_be_visible()
    _expect_icons_painted(browser_page)
    browser_page.wait_for_function("""() => {
        const panel = document.getElementById('settings-panel');
        return Math.abs(panel.getBoundingClientRect().right - innerWidth) < 0.1;
    }""")
    panel_content = browser_page.locator("#settings-panel .jouzetsu-panel-content")
    scroll_top: object = panel_content.evaluate("element => element.scrollTop")
    picker.click()
    options = browser_page.locator("#active-chat-model-options")
    supported_option = options.locator('[data-model-value="browser-test-model"]')
    expect(supported_option.locator(".jouzetsu-capability-badge")).to_have_count(3)
    text_option = options.locator('[data-model-value="text-model"]')
    expect(text_option.locator(".jouzetsu-capability-badge")).to_have_count(0)
    assert "Unknown" not in options.inner_text()
    assert "Vision" not in options.inner_text()
    assert panel_content.evaluate("element => element.scrollTop") == scroll_top
    _ = browser_page.screenshot(path=str(tmp_path / "capability-badges.png"), animations="disabled")
    with browser_page.expect_response("**/chat/model") as saved:
        text_option.click()
    assert saved.value.ok
    expect(capabilities.locator(".jouzetsu-capability-badge")).to_have_count(0)
    expect(picker).to_have_text("Text model")
    profile = browser_server.state.chats[0].inference.selected_profile
    assert profile is not None and profile.model_id == "text-model"
    browser_page.evaluate("""async () => {
        const { createIcon } = await import('/static/app/icons.js');
        document.querySelector('#settings-panel [data-model-choice-content]')
            .append(createIcon('fim'));
    }""")
    _expect_icons_painted(browser_page)
    browser_page.goto("/")
    _open_homepage_utility(browser_page, "backends-button")
    backend_editor = browser_page.locator(f"#backend-{backend.id}")
    backend_editor.locator("summary", has_text="Backend settings").click()
    default_picker = browser_page.get_by_test_id(f"backend-model-{backend.id}")
    default_picker.click()
    default_options = browser_page.locator(f"#backend-model-{backend.id}-options")
    expect(default_options.locator('[data-model-value="browser-test-model"] .jouzetsu-capability-badge')).to_have_count(
        3
    )
    default_picker.press("Escape")
    for label in ("Vision supported", "Tool use supported", "Reasoning supported"):
        expect(backend_editor.get_by_role("img", name=label, exact=True).first).to_be_visible()
    _expect_icons_painted(browser_page)
    default_picker.click()
    default_options.locator('[data-model-value="text-model"]').click()
    expect(default_picker).to_have_text("Text model")
    expect(backend_editor.locator("[data-model-picker-value]")).to_have_value("text-model")
    assert state.config.backends.backends[0].defaults.model_id == "browser-test-model"
    with browser_page.expect_response(f"**/settings/backends/{backend.id}/save") as saved_default:
        backend_editor.get_by_role("button", name="Save backend", exact=True).click()
    assert saved_default.value.ok
    assert state.config.backends.backends[0].defaults.model_id == "text-model"


def test_model_picker_keyboard_selection_and_live_refresh(browser_page: Page, browser_server: BrowserServer) -> None:
    chat = browser_server.state.chats[0]
    message = chat.add_message("user", "A message to edit in the background")
    backend = browser_server.state.config.backends.backends[0]
    _set_browser_models(
        browser_server,
        (
            *(RegisteredModel(ModelDescriptor(f"extra-{index}", f"Extra {index:02}")) for index in range(30)),
            *backend.models,
        ),
    )
    _open_chat_page(browser_page)
    browser_page.get_by_test_id("open-settings-button").click()
    picker = browser_page.get_by_test_id("active-chat-model")
    options = browser_page.locator("#active-chat-model-options")
    text_option = options.locator('[data-model-value="text-model"]')
    picker.focus()
    picker.press("ArrowDown")
    expect(options).to_be_visible()
    picker.press("End")
    expect(picker).to_have_attribute("aria-activedescendant", text_option.get_attribute("id") or "")
    picker.press("Escape")
    expect(options).to_be_hidden()
    expect(browser_page.locator("#settings-panel")).to_have_class(re.compile(r"is-open"))
    profile = chat.inference.selected_profile
    assert profile is not None and profile.model_id == "browser-test-model"
    picker.press("t")
    expect(picker).to_have_attribute("aria-activedescendant", text_option.get_attribute("id") or "")
    with browser_page.expect_response("**/chat/model") as saved:
        picker.press("Enter")
    assert saved.value.ok
    expect(browser_page.locator("#chat-fragment")).to_have_attribute("data-revision", str(chat.revision))
    expect(picker).to_be_focused()
    expect(picker).to_have_text("Text model")
    expect(browser_page.locator('#settings-panel form[action="/chat/model"]')).not_to_have_attribute(
        "data-live-saving", "true"
    )
    picker.press("ArrowDown")
    expect(options).to_be_visible()
    scroll_top = browser_page.evaluate("""() => {
        const element = document.getElementById('active-chat-model-options');
        element.scrollTop = 400;
        return element.scrollTop;
    }""")
    assert scroll_top > 0
    browser_page.evaluate("window.previousModelPicker = document.getElementById('active-chat-model')")
    _edit_message_in_background(browser_page, message.id, "Updated while the picker is open")
    browser_page.wait_for_function("() => window.previousModelPicker !== document.getElementById('active-chat-model')")
    expect(picker).to_have_attribute("aria-expanded", "true")
    expect(options).to_be_visible()
    expect(picker).to_be_focused()
    expect(picker).to_have_attribute("aria-activedescendant", text_option.get_attribute("id") or "")
    _wait_for_message_text(browser_page, message.id, "Updated while the picker is open")
    expect(browser_page.locator('#settings-panel form[action="/chat/model"] input[name="revision"]')).to_have_value(
        str(chat.revision)
    )
    assert options.evaluate("element => element.scrollTop") == scroll_top
    picker.press("Home")
    with browser_page.expect_response("**/chat/model") as cleared:
        picker.press("Enter")
    assert cleared.value.ok
    profile = chat.inference.selected_profile
    assert profile is not None and profile.model_id is None
    expect(picker).to_have_text("No model selected")
    picker.press("ArrowDown")
    picker.press("Tab")
    expect(options).to_be_hidden()
    expect(browser_page.locator("#settings-panel")).to_have_class(re.compile(r"is-open"))


def test_model_picker_touch_selection_and_outside_dismissal(
    touch_browser_page: Page, browser_server: BrowserServer
) -> None:
    page = touch_browser_page
    _open_chat_page(page)
    page.get_by_test_id("open-settings-button").tap()
    picker = page.get_by_test_id("active-chat-model")
    options = page.locator("#active-chat-model-options")
    picker.tap()
    expect(options).to_be_visible()
    with page.expect_response("**/chat/model") as saved:
        options.locator('[data-model-value="text-model"]').tap()
    assert saved.value.ok
    expect(picker).to_have_text("Text model")
    expect(options).to_be_hidden()
    profile = browser_server.state.chats[0].inference.selected_profile
    assert profile is not None and profile.model_id == "text-model"
    picker.tap()
    expect(options).to_be_visible()
    page.get_by_test_id("rename-chat-input").tap()
    expect(options).to_be_hidden()


@pytest.mark.parametrize("unsaved", [False, True])
def test_backend_model_picker_survives_configuration_refresh(
    browser_page: Page, browser_server: BrowserServer, unsaved: bool
) -> None:
    """A dialog refresh retains focus, the popup, and any unsaved default model."""

    backend = browser_server.state.config.backends.backends[0]
    _open_utility_page(browser_page, "/backends")
    browser_page.locator(f"#backend-settings-{backend.id} > summary").click()
    picker = browser_page.get_by_test_id(f"backend-model-{backend.id}")
    browser_page.evaluate("window.originalBackends = document.getElementById('backends-settings')")
    options = browser_page.locator(f"#backend-model-{backend.id}-options")
    picker.click()
    if unsaved:
        options.locator('[data-model-value="text-model"]').click()
        picker.click()
    assert (
        browser_page.evaluate("""async () => {
        const response = await fetch('/settings/global/prompt', {
            method: 'POST',
            headers: {
                'X-Jouzetsu-CSRF': document.querySelector('[data-csrf-token]').dataset.csrfToken,
                'Content-Type': 'application/x-www-form-urlencoded',
            },
            body: new URLSearchParams({system_prompt: 'Changed in the background'}),
        });
        return response.status;
    }""")
        == 200
    )
    browser_page.wait_for_function("() => document.getElementById('backends-settings') !== window.originalBackends")
    expect(picker).to_be_focused()
    expect(picker).to_have_attribute("aria-expanded", "true")
    expect(options).to_be_visible()
    expect(picker).to_have_text("Text model" if unsaved else "Browser test model")


def test_model_picker_touch_scroll_does_not_select_or_dismiss(
    touch_browser_page: Page, browser_server: BrowserServer
) -> None:
    page = touch_browser_page
    backend = browser_server.state.config.backends.backends[0]
    _set_browser_models(
        browser_server,
        (
            *backend.models,
            *(RegisteredModel(ModelDescriptor(f"extra-{index}", f"Extra {index:02}")) for index in range(30)),
        ),
    )
    _open_chat_page(page)
    page.get_by_test_id("open-settings-button").tap()
    picker = page.get_by_test_id("active-chat-model")
    picker.tap()
    options = page.locator("#active-chat-model-options")
    bounds = options.bounding_box()
    assert bounds
    session = page.context.new_cdp_session(page)
    x, y = bounds["x"] + bounds["width"] / 2, bounds["y"] + bounds["height"] - 20
    _dispatch_touch(session, "touchStart", x, y)
    for distance in range(30, 181, 30):
        _dispatch_touch(session, "touchMove", x, y - distance)
    _dispatch_touch(session, "touchEnd")
    page.wait_for_function("() => document.getElementById('active-chat-model-options').scrollTop > 0")
    expect(picker).to_have_attribute("aria-expanded", "true")
    profile = browser_server.state.chats[0].inference.selected_profile
    assert profile is not None and profile.model_id == "browser-test-model"


@pytest.mark.parametrize("location", ["chat", "backend"])
def test_model_picker_fits_its_scroll_container(
    browser_page: Page,
    browser_server: BrowserServer,
    location: Literal["chat", "backend"],
) -> None:
    """A long list remains reachable when the control is near the viewport bottom."""

    browser_page.set_viewport_size({"width": 390, "height": 500})
    backend = browser_server.state.config.backends.backends[0]
    models = tuple(
        replace(
            backend.models[0],
            descriptor=ModelDescriptor(f"model-{index}", f"Model {index:02}"),
        )
        for index in range(30)
    )
    _set_browser_models(browser_server, (*backend.models, *models))
    if location == "chat":
        _open_chat_page(browser_page)
        browser_page.get_by_test_id("open-settings-button").click()
        picker = browser_page.get_by_test_id("active-chat-model")
    else:
        _open_utility_page(browser_page, "/backends")
        browser_page.locator(f"#backend-settings-{backend.id} > summary").click()
        picker = browser_page.get_by_test_id(f"backend-model-{backend.id}")
    picker.evaluate("element => element.scrollIntoView({block: 'end'})")
    picker.click()
    options = browser_page.locator(f"#{picker.get_attribute('id')}-options")
    expect(options).to_be_visible()
    assert options.evaluate("""element => {
        const bounds = element.getBoundingClientRect();
        const container = element.closest('.jouzetsu-panel-content, dialog, .jouzetsu-utility-main');
        const clip = container.getBoundingClientRect();
        return bounds.top >= Math.max(0, clip.top)
            && bounds.bottom <= Math.min(innerHeight, clip.bottom);
    }""")
    picker.press("End")
    last = options.locator('[data-model-value="model-29"]')
    # A pending scroll or viewport refresh can remeasure the list after keyboard navigation.
    picker.evaluate("element => element.scrollIntoView({block: 'center'})")
    browser_page.evaluate("window.dispatchEvent(new Event('resize'))")
    _wait_for_animation_frames(browser_page)
    expect(last).to_be_in_viewport()
    last.click()
    expect(picker).to_have_text("Model 29")


def test_model_picker_typeahead_starts_after_the_current_selection(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    backend = browser_server.state.config.backends.backends[0]
    first, second = backend.models
    second = replace(
        second,
        descriptor=replace(second.descriptor, display_name="Browser alternative"),
    )
    _set_browser_models(browser_server, (first, second))
    _open_chat_page(browser_page)
    browser_page.get_by_test_id("open-settings-button").click()
    picker = browser_page.get_by_test_id("active-chat-model")
    picker.focus()
    picker.press("b")
    alternative = browser_page.locator('#active-chat-model-options [data-model-value="text-model"]')
    expect(picker).to_have_attribute("aria-activedescendant", alternative.get_attribute("id") or "")
    picker.press("b")
    original = browser_page.locator('#active-chat-model-options [data-model-value="browser-test-model"]')
    expect(picker).to_have_attribute("aria-activedescendant", original.get_attribute("id") or "")


@pytest.mark.parametrize("viewport_width", [390, 1280])
def test_phosphor_icons_render_and_continue_keeps_its_armed_variant(
    browser_page: Page, browser_server: BrowserServer, viewport_width: int
) -> None:
    browser_page.set_viewport_size({"width": viewport_width, "height": 844})
    chat = browser_server.state.chats[0]
    _ = chat.add_message("user", "Hello")
    reply = chat.add_message("assistant", "An example reply.")
    _open_chat_page(browser_page)
    sprite_url = browser_page.locator('meta[name="jouzetsu-icons"]').get_attribute("content")
    assert sprite_url and sprite_url.startswith("/static/icons/sprite.svg?v=")
    sprite = browser_page.request.get(sprite_url)
    assert sprite.status == 200
    assert sprite.headers["content-type"] == "image/svg+xml"
    _expect_icons_painted(browser_page)
    control = browser_page.get_by_test_id(f"continue-message-{reply.id}")
    regular = control.locator(".jouzetsu-icon-regular")
    armed = control.locator(".jouzetsu-icon-armed")
    expect(regular).to_have_css("display", "inline")
    expect(armed).to_have_css("display", "none")
    _ = control.evaluate("control => control.classList.add('is-swipe-armed')")
    expect(regular).to_have_css("display", "none")
    expect(armed).to_have_css("display", "inline")
    _expect_icons_painted(browser_page)
    _ = control.evaluate("control => control.classList.remove('is-swipe-armed')")
    browser_page.get_by_test_id("composer-menu-toggle").click()
    _expect_icons_painted(browser_page)
    _ = browser_page.screenshot(path=f"/tmp/jouzetsu-phosphor-{viewport_width}.png")


def test_dynamically_added_controls_use_the_same_phosphor_sprite(
    browser_page: Page,
) -> None:
    _open_utility_page(browser_page, "/settings")
    details = browser_page.get_by_test_id("spelling-replacements-details")
    details.locator("summary").click()
    original = details.locator(".jouzetsu-spelling-arrow use").first.get_attribute("href")
    assert original and original.endswith("#arrow-right")
    details.get_by_role("button", name="Add replacement", exact=True).click()
    expect(details.locator(".jouzetsu-spelling-arrow use").last).to_have_attribute("href", original)
    _expect_icons_painted(browser_page)
    browser_page.goto("/characters")
    with browser_page.expect_navigation(wait_until="load"):
        browser_page.get_by_role("button", name="New character", exact=True).click()
    browser_page.get_by_role("button", name="Add custom field", exact=True).click()
    field_icon = browser_page.locator("[data-character-field-menu-toggle] svg use").last
    expect(field_icon).to_have_attribute("href", original.replace("#arrow-right", "#more"))
    _expect_icons_painted(browser_page)


def test_phosphor_access_and_error_icons_preserve_their_behaviour(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    browser_server.state.config.access.devices["dvc_phosphor-test-0001"] = DeviceAccessSettings(label="Example phone")
    browser_page.goto("/access/denied")
    expect(browser_page.locator(".jouzetsu-access-icon use")).to_have_attribute("href", re.compile(r"#lock$"))
    _expect_icons_painted(browser_page)
    _open_utility_page(browser_page, "/access?error=Example%20error")
    _expect_icons_painted(browser_page)
    expect(browser_page.locator(".jouzetsu-dialog-feedback .jouzetsu-error-icon")).to_be_visible()
    card = browser_page.locator(".jouzetsu-device-card").first
    expect(card.locator(".jouzetsu-device-expand-icon")).to_be_visible()
    expect(card.locator(".jouzetsu-device-collapse-icon")).not_to_be_visible()
    card.locator("summary").click()
    expect(card.locator(".jouzetsu-device-expand-icon")).not_to_be_visible()
    expect(card.locator(".jouzetsu-device-collapse-icon")).to_be_visible()
    _expect_icons_painted(browser_page)
    _ = browser_page.evaluate("""async () => {
        const { NoticeController } = await import('/static/app/notices.js');
        new NoticeController().announce('Client error', true);
    }""")
    expect(browser_page.locator("#notice-area .jouzetsu-error-icon")).to_be_visible()
    _expect_icons_painted(browser_page)


@pytest.mark.parametrize("dark_mode", [False, True])
@pytest.mark.parametrize("style", list(MessageActionStyle))
def test_every_message_action_icon_uses_its_configured_colour(
    browser_page: Page,
    browser_server: BrowserServer,
    tmp_path: Path,
    dark_mode: bool,
    style: MessageActionStyle,
) -> None:
    state = browser_server.state
    state.config.ui.dark_mode = dark_mode
    state.config.ui.message_action_style = style
    chat = state.chats[0]
    first = chat.add_message("user", "First prompt")
    _ = chat.add_message("user", "Additional prompt")
    _ = chat.add_message("assistant", "Initial reply")
    last = chat.add_message("assistant", "Continued reply")
    _open_chat_page(browser_page)
    for marker, action in (
        (f"delete-message-{first.id}", MessageAction.DELETE),
        (f"truncate-{first.id}", MessageAction.DELETE),
        (f"edit-message-{first.id}", MessageAction.EDIT),
        (f"regenerate-message-{last.id}", MessageAction.REGENERATE),
        (f"merge-message-{last.id}", MessageAction.MERGE),
        (f"continue-message-{last.id}", MessageAction.CONTINUE),
    ):
        _expect_message_action_colour(browser_page, marker, action, style)
    for message in browser_page.locator(_MESSAGE_SELECTOR).all():
        expect(message.locator(".jouzetsu-message-action-divider")).to_be_visible()
    _ = browser_page.screenshot(path=str(tmp_path / "message-action-colours.png"))
    browser_page.get_by_test_id("message-input").fill("Next prompt")
    _send_only(browser_page)
    expect(browser_page.get_by_text("Next prompt", exact=True)).to_be_visible()
    _expect_message_action_colour(
        browser_page,
        f"resend-message-{chat.messages[-1].id}",
        MessageAction.CONTINUE,
        style,
    )
    assert (
        browser_page.evaluate("""async () => {
        const response = await fetch('/settings/global/appearance/reset', {
            method: 'POST',
            headers: {'HX-Request': 'true', 'X-Jouzetsu-CSRF': document.querySelector('[data-csrf-token]').dataset.csrfToken},
        });
        return response.status;
    }""")
        == 200
    )
    assert state.config.ui.message_action_style is MessageActionStyle.SEMANTIC
    browser_page.goto("/")
    _open_homepage_utility(browser_page, "global-settings-button")
    browser_page.get_by_test_id("global-settings-appearance-tab").click()
    expect(browser_page.get_by_test_id("message-action-style")).to_have_value("semantic")


def test_send_only_and_shift_click_save_without_generating(browser_page: Page, browser_server: BrowserServer) -> None:
    _open_chat_page(browser_page)
    browser_page.get_by_test_id("message-input").fill("Send only")
    _send_only(browser_page)
    expect(browser_page.get_by_test_id("message-list").get_by_text("Send only", exact=True)).to_be_visible()
    expect(browser_page.get_by_test_id("message-input")).to_have_value("")
    assert not browser_server.client.requests
    browser_page.get_by_test_id("message-input").fill("Shift send")
    browser_page.get_by_test_id("send-message-button").click(modifiers=["Shift"])
    expect(browser_page.get_by_test_id("message-list").get_by_text("Shift send", exact=True)).to_be_visible()
    assert not browser_server.client.requests


def test_rejected_shift_click_does_not_change_the_next_keyboard_send(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    browser_server.state.chats[0].draft = "Keyboard submission"
    _open_chat_page(browser_page)
    browser_page.route(
        "**/chat/send",
        lambda route: route.fulfill(status=409, body="Controlled rejected send"),
    )
    browser_page.get_by_test_id("send-message-button").click(modifiers=["Shift"])
    expect(browser_page.locator("#notice-area")).to_contain_text("Controlled rejected send")
    browser_page.unroute("**/chat/send")
    browser_page.get_by_test_id("message-input").press("Shift+Enter")
    expect(browser_page.get_by_text("Browser test reply", exact=True)).to_be_visible()
    assert len(browser_server.client.requests) == 1


def test_backend_controls_are_usable_on_mobile(browser_page: Page) -> None:
    browser_page.set_viewport_size({"width": 390, "height": 844})
    _open_utility_page(browser_page, "/backends?tab=new")
    form = browser_page.get_by_test_id("add-backend-form")
    expect(form).to_be_visible()
    form.locator('[name="name"]').fill("Second local")
    form.locator('[name="base_url"]').fill("http://localhost:9000/v1")
    with browser_page.expect_navigation():
        form.get_by_role("button", name="Add backend").click()
    expect(browser_page.locator("#backends-settings")).to_be_visible()
    expect(browser_page.get_by_role("tab", name="Second local", exact=False)).to_be_visible()


@pytest.mark.parametrize("width", [390, 960])
def test_missing_model_icons_and_refresh_feedback_recover(
    browser_page: Page, browser_server: BrowserServer, tmp_path: Path, width: int
) -> None:
    descriptors = browser_server.client.descriptors
    browser_server.client.descriptors = ()
    browser_page.set_viewport_size({"width": width, "height": 844})
    _open_utility_page(browser_page, "/backends")
    dialog = browser_page.locator("#backends-settings")
    chat_page = browser_page.context.new_page()
    _open_chat_page(chat_page)
    refresh = dialog.get_by_role("button", name="Refresh models", exact=True)
    expect(refresh).to_have_attribute("title", "Refresh models")
    expect(refresh).to_have_text("")
    refresh.click()
    summary = "Connected · 0 models · default unavailable"
    expect(dialog.locator("[data-backend-inventory]")).to_have_attribute("title", summary)
    expect(dialog.locator("[data-dialog-feedback]").first).to_have_text(summary)
    warnings = dialog.locator('.jouzetsu-model-grid [data-model-availability="unavailable"]')
    expect(warnings).to_have_count(2)
    expect(warnings.first).to_have_attribute("title", "Model unavailable. Refresh models or choose another.")
    expect(chat_page.locator('#composer-status [data-model-availability="unavailable"]')).to_have_count(1)
    expect(chat_page.locator("#composer-status [data-composer-status-state]")).to_have_text("Missing")
    assert browser_page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    browser_page.screenshot(path=tmp_path / f"missing-models-{width}.png", full_page=True)
    browser_server.client.descriptors = descriptors
    browser_page.evaluate(
        """async backendId => {
            const { csrfHeaders } = await import('/static/app/forms.js');
            const response = await fetch(`/settings/backends/${backendId}/test`, {
                method: 'POST', headers: csrfHeaders(),
            });
            if (!response.ok) throw new Error(`Refresh failed: ${response.status}`);
        }""",
        browser_server.state.config.backends.backends[0].id,
    )
    expect(warnings).to_have_count(0)
    expect(chat_page.locator("#composer-status [data-model-availability]")).to_have_count(0)
    expect(dialog.locator("[data-backend-inventory]")).to_have_attribute("title", "Connected · 2 models")
    refresh.click()
    expect(dialog.locator("[data-dialog-feedback]").first).to_have_text("Connected · 2 models")
    chat_page.close()


@pytest.mark.parametrize("viewport_width", [390, 960])
def test_homepage_utilities_and_backend_connection_tabs(browser_page: Page, viewport_width: int) -> None:
    browser_page.set_viewport_size({"width": viewport_width, "height": 844})
    browser_page.goto("/")
    expect(browser_page.get_by_test_id("launch-chats-link")).to_be_visible()
    expect(browser_page.get_by_test_id("launch-characters-link")).to_be_visible()
    _open_homepage_utility(browser_page, "backends-button")
    dialog = browser_page.locator("#backends-settings")
    expect(dialog).to_be_visible()
    expect(dialog.locator(".jouzetsu-backend-default-form")).to_have_css("display", "grid")
    tabs = dialog.get_by_role("tab")
    expect(tabs).to_have_count(2)
    expect(tabs.first).to_have_attribute("title", "Not checked")
    expect(tabs.first.locator('[data-tab-indicator="warning"]')).to_be_visible()
    expect(tabs.first).not_to_contain_text("Unknown")
    tabs.last.focus()
    tabs.last.press("Enter")
    form = browser_page.get_by_test_id("add-backend-form")
    form.locator('[name="name"]').fill("Second connection")
    form.locator('[name="kind"]').select_option("openai_compatible")
    form.locator('[name="base_url"]').fill("http://localhost:9000/v1")
    with browser_page.expect_navigation():
        form.get_by_role("button", name="Add backend").click()
    assert browser_page.url.split("?", maxsplit=1)[0].endswith("/backends")
    second = dialog.get_by_role("tab", name="Second connection", exact=False)
    expect(second).to_have_attribute("aria-selected", "true")
    expect(dialog.get_by_role("tab")).to_have_count(3)
    expect(dialog.get_by_role("tab").last).to_have_text("+ New Backend")
    second.press("Home")
    expect(dialog.get_by_role("tab").first).to_have_attribute("aria-selected", "true")
    expect(dialog.get_by_role("tab").first).to_be_focused()
    browser_page.get_by_role("link", name="Jouzetsu home", exact=True).click()
    _open_homepage_utility(browser_page, "global-settings-button")
    expect(browser_page.locator('#global-settings [role="tab"]')).to_have_text(["Behaviour", "Appearance"])


@pytest.mark.parametrize("viewport_width", [390, 1280])
@pytest.mark.parametrize(
    "path, active, default", [("/settings", "appearance", "behaviour"), ("/access", "logs", "access")]
)
def test_utility_tabs_survive_reload_and_browser_history(
    browser_page: Page, browser_server: BrowserServer, viewport_width: int, path: str, active: str, default: str
) -> None:
    browser_page.set_viewport_size({"width": viewport_width, "height": 844})
    _open_utility_page(browser_page, path)
    settings = browser_page.locator("[data-utility-page]")
    active_tab = settings.locator(f'[role="tab"][data-tab-name="{active}"]')
    active_tab.click()
    expect(browser_page).to_have_url(f"{browser_server.base_url}{path}?tab={active}")
    browser_page.reload()
    expect(active_tab).to_have_attribute("aria-selected", "true")
    settings.locator(f'[role="tab"][data-tab-name="{default}"]').click()
    browser_page.go_back()
    expect(active_tab).to_have_attribute("aria-selected", "true")
    expect(browser_page).to_have_url(f"{browser_server.base_url}{path}?tab={active}")
    expect(browser_page.locator("dialog[open]")).to_have_count(0)
    browser_page.get_by_role("link", name="Jouzetsu home", exact=True).click()
    expect(browser_page.get_by_test_id("launch-chats-link")).to_be_visible()
    browser_page.go_back()
    expect(active_tab).to_have_attribute("aria-selected", "true")


@pytest.mark.parametrize("path", ["/settings", "/backends", "/access"])
def test_unknown_utility_tab_replaces_the_url_with_the_selected_tab(
    browser_page: Page, browser_server: BrowserServer, path: str
) -> None:
    browser_page.add_init_script("window.initialHistoryLength = history.length;")
    _open_utility_page(browser_page, f"{path}?tab=unknown#page-section")
    selected = browser_page.locator('[data-utility-page] [role="tab"][aria-selected="true"][data-tab-name]')
    name = selected.get_attribute("data-tab-name")
    assert name
    expect(browser_page).to_have_url(f"{browser_server.base_url}{path}?tab={name}#page-section")
    assert browser_page.evaluate("history.length === window.initialHistoryLength")


def test_dragging_a_text_selection_onto_the_backdrop_keeps_the_dialog_open(browser_page: Page) -> None:
    _open_utility_page(browser_page, "/backends")
    browser_page.get_by_role("button", name="Configure Browser test model", exact=True).click()
    dialog = browser_page.locator("dialog[data-model-dialog][open]")
    alias = dialog.locator('input[name="alias"]')
    alias.fill("Unsaved alias")
    alias.hover()
    browser_page.mouse.down()
    browser_page.mouse.move(0, 0, steps=5)
    browser_page.mouse.up()

    expect(dialog).to_be_visible()
    expect(alias).to_have_value("Unsaved alias")
    assert alias.evaluate("input => input.selectionStart < input.selectionEnd")

    browser_page.mouse.down()
    alias.hover()
    browser_page.mouse.up()
    expect(dialog).to_be_visible()

    browser_page.mouse.click(0, 0)
    expect(dialog).to_be_hidden()


def test_cancelled_backdrop_press_cannot_dismiss_a_dialog(touch_browser_page: Page) -> None:
    page = touch_browser_page
    _open_utility_page(page, "/backends")
    page.get_by_role("button", name="Configure Browser test model", exact=True).tap()
    dialog = page.locator("dialog[data-model-dialog][open]")
    dialog.evaluate("""dialog => {
        const send = (type, pointerId) => dialog.dispatchEvent(new PointerEvent(type, {
            bubbles: true, isPrimary: true, pointerId, pointerType: "touch", clientX: 2, clientY: 2,
        }));
        send("pointerdown", 1);
        send("pointercancel", 1);
        send("click", 1);
        send("pointerdown", 2);
        send("click", 3);
    }""")
    expect(dialog).to_be_visible()
    page.touchscreen.tap(2, 2)
    expect(dialog).to_be_hidden()


@pytest.mark.parametrize("viewport_width", [390, 1280])
def test_model_dialog_preserves_edits_and_cancel_discards_them(
    browser_page: Page,
    browser_server: BrowserServer,
    tmp_path: Path,
    viewport_width: int,
) -> None:
    browser_page.set_viewport_size({"width": viewport_width, "height": 844})
    backend = browser_server.state.config.backends.backends[0]
    _open_utility_page(browser_page, "/backends")
    parent = browser_page.locator("#backends-settings")
    card = parent.locator('[data-model-card="browser-test-model"]')
    expect(card.get_by_role("button")).to_have_count(1)
    expect(card.locator(".jouzetsu-model-identifier")).to_have_count(0)
    assert parent.evaluate("element => element.scrollWidth <= element.clientWidth")
    browser_page.screenshot(path=str(tmp_path / f"backends-{viewport_width}.png"))
    card.get_by_role("button").click()
    dialog = browser_page.locator("dialog[data-model-dialog][open]")
    alias = dialog.locator('input[name="alias"]')
    alias.fill("Unfinished alias")
    browser_page.evaluate("window.originalBackends = document.getElementById('backends-settings')")
    token = browser_page.locator("[data-csrf-token]").get_attribute("data-csrf-token")
    assert token is not None
    response = browser_page.request.post(
        "/settings/global/prompt",
        headers={"X-Jouzetsu-CSRF": token},
        form={"system_prompt": "Refresh while editing a model"},
    )
    assert response.ok
    browser_page.wait_for_function("() => document.getElementById('backends-settings') !== window.originalBackends")
    expect(dialog).to_be_visible()
    expect(alias).to_have_value("Unfinished alias")
    expect(alias).to_be_focused()
    browser_page.screenshot(path=str(tmp_path / f"model-dialog-{viewport_width}.png"))
    dialog.get_by_role("button", name="Cancel", exact=True).click()
    expect(browser_page.locator("dialog[data-model-dialog][open]")).to_have_count(0)
    expect(parent).to_be_visible()
    expect(card.get_by_role("button")).to_be_focused()
    card.get_by_role("button").click()
    expect(alias).to_have_value("")
    alias.fill("Saved alias")
    with browser_page.expect_response(f"**/settings/backends/{backend.id}/alias") as saved:
        dialog.get_by_role("button", name="Save model", exact=True).click()
    assert saved.value.ok
    expect(browser_page.locator("dialog[data-model-dialog][open]")).to_have_count(0)
    expect(card.get_by_role("button", name="Configure Saved alias")).to_be_visible()
    assert browser_server.state.config.backends.backend(backend.id).model("browser-test-model").alias == "Saved alias"
    assert browser_server.state.config.backends.backend(backend.id).defaults == backend.defaults


@pytest.fixture()
def model_deletion(browser_server: BrowserServer) -> Iterator[AsyncMock]:
    from jouzetsu.backend_models import BackendKind

    state = browser_server.state
    backend = replace(state.config.backends.backends[0], kind=BackendKind.OLLAMA)
    state.config.backends = replace(state.config.backends, backends=(backend,))
    first, *others = browser_server.client.descriptors
    browser_server.client.descriptors = (replace(first, loaded_instance_ids=(first.key,)), *others)
    deletion = AsyncMock()

    async def delete_model(model_id: str) -> None:
        browser_server.client.descriptors = tuple(
            descriptor for descriptor in browser_server.client.descriptors if descriptor.key != model_id
        )

    deletion.delete_model.side_effect = delete_model
    with patch.object(BrowserTestBackend, "model_deletion", new_callable=PropertyMock, return_value=deletion):
        yield deletion


@pytest.mark.parametrize("width", [390, 960])
def test_model_dialog_deletion_requires_confirmation_and_updates_models(
    browser_page: Page, browser_server: BrowserServer, model_deletion: AsyncMock, width: int
) -> None:
    state = browser_server.state
    backend = state.config.backends.backends[0]
    browser_page.set_viewport_size({"width": width, "height": 800})
    _open_utility_page(browser_page, "/backends")
    with browser_page.expect_response(f"**/settings/backends/{backend.id}/test"):
        browser_page.get_by_role("button", name="Refresh models", exact=True).click()
    card = browser_page.locator('[data-model-card="browser-test-model"]')
    expect(card.get_by_role("button", name="Unload", exact=True)).to_be_visible()
    expect(card.get_by_role("button", name="Delete", exact=True)).to_have_count(0)
    card.get_by_role("button", name="Configure Browser test model", exact=True).click()
    dialog = browser_page.locator("dialog[data-model-dialog][open]")
    alias = dialog.locator('input[name="alias"]')
    alias.fill("Unfinished alias")
    button = dialog.get_by_role("button", name="Delete", exact=True)
    expect(button).to_be_visible()
    assert button.evaluate(
        """button => {
            const buttonBox = button.getBoundingClientRect();
            const dialogBox = button.closest('dialog').getBoundingClientRect();
            return buttonBox.left >= dialogBox.left && buttonBox.right <= dialogBox.right;
        }"""
    )

    browser_page.once("dialog", lambda dialog: dialog.dismiss())
    button.click()
    model_deletion.delete_model.assert_not_awaited()
    expect(dialog).to_be_visible()
    expect(alias).to_have_value("Unfinished alias")

    browser_page.once("dialog", lambda dialog: dialog.accept())
    with browser_page.expect_response(f"**/settings/backends/{backend.id}/delete-model") as response:
        button.click()
    assert response.value.status == 200
    expect(dialog).to_have_count(0)
    expect(browser_page.locator("#backends-settings")).to_be_visible()
    expect(card).to_have_count(0)
    expect(browser_page.locator('[data-model-card="text-model"]')).to_be_visible()
    model_deletion.delete_model.assert_awaited_once_with("browser-test-model")
    assert state.config.backends.backend(backend.id).defaults.model_id is None


def test_failed_model_deletion_preserves_dialog_edits(
    browser_page: Page, browser_server: BrowserServer, model_deletion: AsyncMock
) -> None:
    backend = browser_server.state.config.backends.backends[0]
    model_deletion.delete_model.side_effect = ValueError("Model is busy")
    _open_utility_page(browser_page, "/backends")
    browser_page.get_by_role("button", name="Configure Browser test model", exact=True).click()
    dialog = browser_page.locator("dialog[data-model-dialog][open]")
    alias = dialog.locator('input[name="alias"]')
    alias.fill("Keep these unsaved edits")
    browser_page.once("dialog", lambda confirmation: confirmation.accept())
    with browser_page.expect_response(f"**/settings/backends/{backend.id}/delete-model") as response:
        dialog.get_by_role("button", name="Delete", exact=True).click()
    assert response.value.status == 400
    expect(dialog).to_be_visible()
    expect(dialog.get_by_role("alert")).to_contain_text("Model is busy")
    expect(alias).to_have_value("Keep these unsaved edits")
    expect(dialog.get_by_role("button", name="Delete", exact=True)).to_be_enabled()
    assert browser_server.state.config.backends.backend(backend.id).model("browser-test-model").alias == ""


def test_remote_model_deletion_preserves_unsaved_edits_until_the_dialog_closes(
    browser_page: Page, browser_server: BrowserServer, model_deletion: AsyncMock
) -> None:
    backend = browser_server.state.config.backends.backends[0]
    _open_utility_page(browser_page, "/backends")
    card = browser_page.locator('[data-model-card="browser-test-model"]')
    card.get_by_role("button", name="Configure Browser test model", exact=True).click()
    dialog = browser_page.locator("dialog[data-model-dialog][open]")
    alias = dialog.locator('input[name="alias"]')
    alias.fill("Keep these unsaved edits")
    token = browser_page.locator("[data-csrf-token]").get_attribute("data-csrf-token") or ""
    response = browser_page.request.post(
        f"/settings/backends/{backend.id}/delete-model",
        headers={"X-Jouzetsu-CSRF": token, "HX-Request": "true"},
        form={"model_id": "browser-test-model", "backend_fingerprint": backend_fingerprint(backend)},
    )
    assert response.ok
    model_deletion.delete_model.assert_awaited_once_with("browser-test-model")
    expect(alias).to_have_value("Keep these unsaved edits")
    dialog.get_by_role("button", name="Cancel", exact=True).click()
    expect(card).to_have_count(0)


def _configure_loaded_model(browser_server: BrowserServer, monkeypatch: pytest.MonkeyPatch) -> BackendConfig:
    from jouzetsu.backend_models import BackendKind, ModelManagementSettings

    state = browser_server.state
    backend = state.config.backends.backends[0]
    state.config.backends = replace(
        state.config.backends,
        backends=(
            replace(
                backend,
                kind=BackendKind.LM_STUDIO,
                model_management=ModelManagementSettings(),
            ),
        ),
    )
    browser_server.client.native = True
    browser_server.client.loaded = True

    async def discover_models() -> ModelDiscovery:
        first, *others = browser_server.client.descriptors
        return ModelDiscovery(
            True,
            (
                replace(
                    first,
                    loaded_instance_ids=("instance",) if browser_server.client.loaded else (),
                ),
                *others,
            ),
        )

    monkeypatch.setattr(browser_server.client, "discover_models", discover_models)
    return state.config.backends.backend(backend.id)


def test_composer_unloads_only_the_selected_model_and_preserves_the_draft(
    browser_page: Page, browser_server: BrowserServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    page = browser_page
    backend = _configure_loaded_model(browser_server, monkeypatch)
    _open_chat_page(page)
    message = page.get_by_test_id("message-input")
    message.fill("Keep this draft")
    toggle = page.get_by_test_id("composer-menu-toggle")
    toggle.press("Enter")
    menu = page.locator("[data-composer-menu]")
    unload = menu.get_by_role("button", name="Unload", exact=True)
    expect(menu.get_by_role("button", name="Free VRAM")).to_be_disabled()
    expect(unload).to_be_enabled()
    with page.expect_request(f"**/settings/backends/{backend.id}/unload") as request:
        unload.press("Enter")
    expect(page.locator("#notice-area")).to_contain_text("Model unloaded")
    assert "model_id=browser-test-model" in (request.value.post_data or "")
    assert "content=" not in (request.value.post_data or "")
    assert browser_server.client.unloads == ["instance"]
    assert not browser_server.state.chats[0].messages
    expect(message).to_have_value("Keep this draft")
    first, other = browser_server.client.descriptors
    browser_server.client.descriptors = first, replace(other, loaded_instance_ids=("other",))
    _ = _open_menu_with_inactive_action(page, "unload")
    expect(unload).to_be_disabled()


def test_composer_rejects_unload_after_another_client_changes_the_model(
    browser_page: Page, browser_server: BrowserServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    page = browser_page
    backend = _configure_loaded_model(browser_server, monkeypatch)
    _open_chat_page(page)
    page.get_by_test_id("composer-menu-toggle").click()
    button = page.locator('[data-memory-action="unload"]')
    expect(button).to_be_enabled()
    chat = browser_server.state.chats[0]
    profile = chat.inference.selected_profile
    assert profile
    chat.inference = chat.inference.set_profile(replace(profile, model_id="text-model"))
    with page.expect_response(f"**/settings/backends/{backend.id}/unload") as response:
        button.click()
    assert response.value.status == 409
    expect(page.locator("#notice-area")).to_contain_text("selected chat model changed")
    assert not browser_server.client.unloads


@pytest.mark.parametrize("action", ["unload", "free-memory"])
def test_composer_memory_action_retains_focus_and_pending_state_across_refresh(
    browser_page: Page,
    browser_server: BrowserServer,
    monkeypatch: pytest.MonkeyPatch,
    action: Literal["unload", "free-memory"],
) -> None:
    page = browser_page
    if action == "unload":
        backend = _configure_loaded_model(browser_server, monkeypatch)
    else:
        backend, _, _ = _configure_memory_release(browser_server, monkeypatch)
        monkeypatch.setattr(
            "jouzetsu.web.view_models._image_workflows", Mock(return_value=_memory_workflows(backend)[1:])
        )
        page.once("dialog", lambda confirmation: confirmation.accept())
    pending: list[Route] = []
    page.route(f"**/settings/backends/{backend.id}/{action}", lambda route: pending.append(route))
    _expose_event_source(page)
    _open_chat_page(page)
    toggle = page.get_by_test_id("composer-menu-toggle")
    toggle.click()
    button = page.locator(f'[data-memory-action="{action}"]')
    expect(button).to_be_enabled()
    button.focus()
    _refresh_chat_from_event(page)
    expect(button).to_be_focused()
    button.press("Enter")
    _refresh_chat_from_event(page)
    toggle.click()
    expect(button).to_be_visible()
    assert button.evaluate("button => button.form.getAttribute('aria-busy')") == "true"
    expect(button).to_be_disabled()
    pending[0].continue_()
    expect(page.locator("#notice-area")).to_contain_text(
        "Model unloaded" if action == "unload" else "VRAM release requested"
    )


def test_composer_memory_actions_are_independent_during_generation(
    browser_page: Page, browser_server: BrowserServer, monkeypatch: pytest.MonkeyPatch, response_gates: ResponseGates
) -> None:
    from jouzetsu.backend_models import BackendKind

    page = browser_page
    _ = _configure_loaded_model(browser_server, monkeypatch)
    studio = BackendConfig.create(BackendKind.COMFYUI, "Studio", "http://localhost:8188")
    page.route(f"**/settings/backends/{studio.id}/free-memory/ready", lambda route: route.fulfill(json={"ready": True}))
    with patch("jouzetsu.web.view_models._image_workflows", return_value=_memory_workflows(studio)[1:]):
        _open_chat_page(page)
        page.get_by_test_id("message-input").fill("Generate a reply")
        page.get_by_test_id("send-message-button").click()
        expect(page.get_by_test_id("stop-generation-button")).to_be_visible()
        menu = _open_menu_with_inactive_action(page, "unload")
        expect(menu.get_by_role("button", name="Unload")).to_be_disabled()
        expect(menu.get_by_role("button", name="Free VRAM")).to_be_enabled()
        response_gates.first_token.set()
        response_gates.response.set()
        response_gates.completion.set()
        expect(menu.get_by_role("button", name="Unload")).to_be_enabled()
        expect(menu.get_by_role("button", name="Free VRAM")).to_be_enabled()


def test_only_loaded_models_have_an_unload_action_on_the_card(
    browser_page: Page, browser_server: BrowserServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = browser_server.state
    backend = _configure_loaded_model(browser_server, monkeypatch)
    _open_utility_page(browser_page, "/backends")
    cards = browser_page.locator(".jouzetsu-model-grid")
    expect(cards.locator(".jouzetsu-model-load-state")).to_have_count(0)
    expect(cards.get_by_role("button", name="Unload", exact=True)).to_have_count(0)
    with browser_page.expect_response(f"**/settings/backends/{backend.id}/test"):
        browser_page.get_by_role("button", name="Refresh models", exact=True).click()
    loaded_card = cards.locator('[data-model-card="browser-test-model"]')
    expect(loaded_card.get_by_role("button", name="Unload", exact=True)).to_be_visible()
    expect(cards.get_by_role("button", name="Load", exact=True)).to_have_count(0)
    expect(cards.locator('[data-model-card="text-model"]').get_by_role("button")).to_have_count(1)
    loaded_card.get_by_role("button", name="Configure Browser test model").click()
    dialog = browser_page.locator("dialog[data-model-dialog][open]")
    expect(dialog.get_by_role("button", name="Load", exact=True)).to_be_visible()
    expect(dialog.get_by_role("button", name="Unload", exact=True)).to_be_visible()
    expect(dialog.get_by_role("button", name="Delete", exact=True)).to_have_count(0)
    alias = dialog.locator('input[name="alias"]')
    alias.fill("Keep this unfinished edit")
    with browser_page.expect_response(f"**/settings/backends/{backend.id}/load") as loaded:
        dialog.get_by_role("button", name="Load", exact=True).click()
    assert loaded.value.ok
    expect(alias).to_have_value("Keep this unfinished edit")
    expect(dialog).to_be_visible()
    assert state.config.backends.backend(backend.id).model("browser-test-model").alias == ""
    dialog.get_by_role("button", name="Cancel", exact=True).click()
    with browser_page.expect_response(f"**/settings/backends/{backend.id}/unload") as response:
        loaded_card.get_by_role("button", name="Unload", exact=True).click()
    assert response.value.ok
    expect(loaded_card.get_by_role("button", name="Unload", exact=True)).to_have_count(0)
    expect(loaded_card.get_by_text("Unloaded", exact=True)).to_have_count(0)
    assert browser_server.client.unloads == ["instance"]
    expect(browser_page.locator("dialog[data-model-dialog][open]")).to_have_count(0)
    browser_server.client.loaded = True
    token = browser_page.locator("[data-csrf-token]").get_attribute("data-csrf-token")
    assert token is not None
    response = browser_page.request.post(f"/settings/backends/{backend.id}/test", headers={"X-Jouzetsu-CSRF": token})
    assert response.ok
    expect(loaded_card.get_by_role("button", name="Unload", exact=True)).to_be_visible()


def test_default_model_action_preserves_sampling_and_existing_chat_profile(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    state = browser_server.state
    backend = state.config.backends.backends[0]
    profile = state.chats[0].inference.selected_profile
    _open_utility_page(browser_page, "/backends")
    browser_page.get_by_role("button", name="Configure Text model", exact=True).click()
    dialog = browser_page.locator("dialog[data-model-dialog][open]")
    alias = dialog.locator('input[name="alias"]')
    alias.fill("My text model")
    with browser_page.expect_response(f"**/settings/backends/{backend.id}/default-model") as saved:
        dialog.get_by_role("button", name="Set as default", exact=True).click()
    assert saved.value.ok
    expect(dialog.get_by_text("Default model", exact=True)).to_be_visible()
    current = state.config.backends.backend(backend.id)
    assert current.defaults == replace(backend.defaults, model_id="text-model")
    assert current.model("text-model").alias == ""
    assert state.chats[0].inference.selected_profile == profile
    expect(alias).to_have_value("My text model")
    with browser_page.expect_response(f"**/settings/backends/{backend.id}/alias") as renamed:
        dialog.get_by_role("button", name="Save model", exact=True).click()
    assert renamed.value.ok
    expect(
        browser_page.locator('[data-model-card="text-model"]').get_by_text("Default model", exact=True)
    ).to_be_visible()


def test_backend_action_progress_and_errors_survive_live_refresh(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    from jouzetsu.backend_models import BackendKind, ModelManagementSettings

    state = browser_server.state
    backend = replace(
        state.config.backends.backends[0],
        kind=BackendKind.LM_STUDIO,
        model_management=ModelManagementSettings(),
    )
    state.config.backends = replace(state.config.backends, backends=(backend,))
    browser_server.client.native = True
    _open_utility_page(browser_page, "/backends")
    browser_page.get_by_role("button", name="Configure Browser test model", exact=True).click()
    dialog = browser_page.locator("dialog[data-model-dialog][open]")
    alias = dialog.locator('input[name="alias"]')
    alias.fill("Keep this edit")
    pending: list[Route] = []

    def hold_load(route: Route) -> None:
        pending.append(route)

    path = f"**/settings/backends/{backend.id}/load"
    browser_page.route(path, hold_load)
    dialog.get_by_role("button", name="Load", exact=True).click()
    expect(dialog.get_by_role("button", name="Loading…", exact=True)).to_be_disabled()
    expect(dialog.get_by_role("button", name="Unload", exact=True)).to_be_disabled()
    browser_page.evaluate("window.originalBackends = document.getElementById('backends-settings')")
    token = browser_page.locator("[data-csrf-token]").get_attribute("data-csrf-token")
    assert token is not None
    assert browser_page.request.post(
        "/settings/global/prompt",
        headers={"X-Jouzetsu-CSRF": token},
        form={"system_prompt": "Refresh during a model operation"},
    ).ok
    browser_page.wait_for_function("() => document.getElementById('backends-settings') !== window.originalBackends")
    expect(dialog.get_by_role("button", name="Loading…", exact=True)).to_be_disabled()
    expect(dialog.get_by_role("button", name="Unload", exact=True)).to_be_disabled()
    assert len(pending) == 1
    pending.pop().fulfill(status=400, content_type="text/plain", body="The model could not be loaded.")
    feedback = dialog.locator("[data-dialog-feedback]")
    expect(feedback).to_contain_text("The model could not be loaded.")
    expect(feedback).to_have_attribute("role", "alert")
    assert feedback.evaluate("""element => {
        const bounds = element.getBoundingClientRect();
        return element.contains(document.elementFromPoint(bounds.x + bounds.width / 2, bounds.y + bounds.height / 2));
    }""")
    expect(alias).to_have_value("Keep this edit")
    expect(dialog.get_by_role("button", name="Load", exact=True)).to_be_enabled()
    expect(dialog.get_by_role("button", name="Unload", exact=True)).to_be_enabled()
    browser_page.unroute(path, hold_load)
    with browser_page.expect_response(path) as loaded:
        dialog.get_by_role("button", name="Load", exact=True).click()
    assert loaded.value.ok
    expect(feedback).to_have_text("Model loaded")
    expect(feedback).to_have_attribute("role", "status")
    expect(alias).to_have_value("Keep this edit")


@pytest.mark.parametrize("viewport_width", [390, 1280])
def test_backend_header_and_new_tab_remain_reachable(
    browser_page: Page, browser_server: BrowserServer, viewport_width: int, tmp_path: Path
) -> None:
    backend = browser_server.state.config.backends.backends[0]
    _set_browser_models(
        browser_server,
        (
            *backend.models,
            *(RegisteredModel(ModelDescriptor(f"sample-{index}", f"Sample model {index}")) for index in range(18)),
        ),
    )
    browser_page.set_viewport_size({"width": viewport_width, "height": 600})
    _open_utility_page(browser_page, "/backends")
    _add_browser_backends(browser_page, 5)
    dialog = browser_page.locator("#backends-settings")
    expect(dialog.get_by_role("tab")).to_have_count(7)
    new_tab = dialog.get_by_role("tab", name="+ New Backend", exact=True)
    assert new_tab.evaluate("""element => {
        const tab = element.getBoundingClientRect();
        const list = element.closest('[role=tablist]').getBoundingClientRect();
        return tab.left >= list.left && tab.right <= list.right + 1;
    }""")
    browser_page.evaluate("() => document.fonts.ready")
    for position in ("middle", "end"):
        header_gap = browser_page.evaluate(
            """position => {
            const main = document.getElementById('utility-main');
            main.scrollTop = position === 'middle' ? 120 : main.scrollHeight;
            const header = document.querySelector('#backends-settings > .jouzetsu-modal-card > .jouzetsu-dialog-header');
            return header.getBoundingClientRect().top - main.getBoundingClientRect().top - main.clientTop;
        }""",
            position,
        )
        _wait_for_animation_frames(browser_page)
        browser_page.screenshot(path=str(tmp_path / f"backends-scrolled-{position}.png"), animations="disabled")
        assert abs(header_gap) <= 1, f"Content can paint in the {header_gap}px gap above the sticky header"
    home = browser_page.get_by_role("link", name="Jouzetsu home", exact=True)
    expect(home).to_be_in_viewport()
    expect(new_tab).to_be_in_viewport()
    assert home.evaluate("""element => {
        const bounds = element.getBoundingClientRect();
        return element.contains(document.elementFromPoint(bounds.x + bounds.width / 2, bounds.y + bounds.height / 2));
    }""")
    new_tab.click()
    expect(browser_page.get_by_test_id("add-backend-form")).to_be_visible()
    home.click()
    expect(browser_page.get_by_test_id("launch-chats-link")).to_be_visible()


@pytest.mark.parametrize(
    "kind, example",
    [
        ("lm_studio", "http://localhost:1234/v1"),
        ("ollama", "http://127.0.0.1:11434"),
        ("strata", "http://localhost:18090/v1"),
        ("openai_compatible", "http://localhost:8080/v1"),
    ],
)
def test_backend_type_updates_hints_without_overwriting_entered_values(
    browser_page: Page, kind: str, example: str
) -> None:
    _open_utility_page(browser_page, "/backends?tab=new")
    form = browser_page.get_by_test_id("add-backend-form")
    name = form.get_by_role("textbox", name="Name", exact=True)
    url = form.get_by_role("textbox", name="API base URL", exact=True)
    name.fill("Custom connection")
    url.fill("http://example.test:9090/v1")
    form.get_by_role("combobox", name="Backend type", exact=True).select_option(kind)
    expect(url).to_have_attribute("placeholder", example)
    expect(form.locator("[data-backend-url-example]")).to_have_text(example)
    expect(url).to_have_value("http://example.test:9090/v1")
    expect(name).to_have_value("Custom connection")
    expect(form.get_by_role("option", name="OpenAI-compatible API", exact=True)).to_have_count(1)


def test_default_backend_can_be_saved_repeatedly_without_background_events(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    browser_page.add_init_script("delete window.EventSource;")
    _open_utility_page(browser_page, "/backends")
    form = browser_page.locator(".jouzetsu-backend-default-form")
    selection = form.get_by_role("combobox")
    for backend_id in ("", browser_server.state.config.backends.backends[0].id):
        selection.select_option(backend_id)
        with browser_page.expect_response("**/settings/backends/default") as saved:
            form.get_by_role("button", name="Save default", exact=True).click()
        assert saved.value.ok
        expect(form).not_to_have_attribute("aria-busy", "true")
        assert browser_server.state.config.backends.default_backend_id == (backend_id or None)


def test_model_default_action_cannot_silently_overwrite_dirty_backend_defaults(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    backend = browser_server.state.config.backends.backends[0]
    _open_utility_page(browser_page, "/backends")
    settings = browser_page.locator(f"#backend-settings-{backend.id}")
    settings.get_by_text("Backend settings", exact=True).click()
    settings.get_by_role("textbox", name="Name", exact=True).fill("Unsaved name")
    browser_page.get_by_role("button", name="Configure Text model", exact=True).click()
    dialog = browser_page.locator("dialog[data-model-dialog][open]")
    dialog.get_by_role("button", name="Set as default", exact=True).click()
    expect(dialog.get_by_text("Default model", exact=True)).to_be_visible()
    dialog.get_by_role("button", name="Cancel", exact=True).click()
    with browser_page.expect_response(f"**/settings/backends/{backend.id}/save") as saved:
        settings.get_by_role("button", name="Save backend", exact=True).click()
    assert saved.value.status == 409
    assert browser_server.state.config.backends.backend(backend.id).defaults.model_id == "text-model"
    expect(settings.get_by_role("textbox", name="Name", exact=True)).to_have_value("Unsaved name")


def test_backend_tab_scroll_survives_live_refresh(
    browser_page: Page,
) -> None:
    browser_page.set_viewport_size({"width": 390, "height": 844})
    _open_utility_page(browser_page, "/backends")
    _add_browser_backends(browser_page, 8)
    expect(browser_page.locator("#backends-settings [role=tab]")).to_have_count(10)
    tabs = browser_page.locator("#backends-settings [role=tablist]")
    expected_scroll: float = tabs.evaluate("element => { element.scrollLeft = 120; return element.scrollLeft; }")
    assert expected_scroll > 0
    browser_page.evaluate("window.originalBackends = document.getElementById('backends-settings')")
    token = browser_page.locator("[data-csrf-token]").get_attribute("data-csrf-token")
    assert token is not None
    assert browser_page.request.post(
        "/settings/global/prompt",
        headers={"X-Jouzetsu-CSRF": token},
        form={"system_prompt": "Refresh while browsing backend tabs"},
    ).ok
    browser_page.wait_for_function("() => document.getElementById('backends-settings') !== window.originalBackends")
    assert abs(tabs.evaluate("element => element.scrollLeft") - expected_scroll) <= 1


def test_removing_backend_discards_only_its_own_unsaved_edits(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    _open_utility_page(browser_page, "/backends")
    _add_browser_backends(browser_page, 1)
    dialog = browser_page.locator("#backends-settings")
    expect(dialog.get_by_role("tab")).to_have_count(3)
    retained, target = browser_server.state.config.backends.backends
    for backend in (retained, target):
        dialog.get_by_test_id(f"backends-settings-{backend.id}-tab").click()
        settings = browser_page.locator(f"#backend-settings-{backend.id}")
        settings.get_by_text("Backend settings", exact=True).click()
        settings.get_by_role("textbox", name="Name", exact=True).fill(f"Unsaved {backend.name}")
    browser_page.once("dialog", lambda confirmation: confirmation.accept())
    with browser_page.expect_response(f"**/settings/backends/{target.id}/remove") as removed:
        browser_page.locator(f"#backend-settings-{target.id}").get_by_role(
            "button", name="Remove backend", exact=True
        ).click()
    assert removed.value.ok, removed.value.text()
    expect(dialog.get_by_test_id(f"backends-settings-{target.id}-tab")).to_have_count(0)
    expect(dialog.get_by_role("tab")).to_have_count(2)
    expect(browser_page).to_have_url(f"{browser_server.base_url}/backends?tab={retained.id}")
    expect(browser_page.locator(f'#backend-settings-{retained.id} input[name="name"]')).to_have_value(
        f"Unsaved {retained.name}"
    )
    assert browser_server.state.config.backends.backends == (retained,)


def _add_browser_backends(page: Page, count: int) -> None:
    token = page.locator("[data-csrf-token]").get_attribute("data-csrf-token")
    assert token is not None
    for index in range(count):
        assert page.request.post(
            "/settings/backends/new",
            headers={"X-Jouzetsu-CSRF": token},
            form={
                "kind": "ollama",
                "name": f"Additional backend {index}",
                "base_url": "http://127.0.0.1:11434",
            },
        ).ok


def test_typing_during_send_keeps_the_next_draft_ordered(browser_page: Page, browser_server: BrowserServer) -> None:
    _open_chat_page(browser_page)
    browser_page.evaluate("""() => {
        const original = fetch.bind(window);
        window.fetch = async (url, options) => {
            const response = await original(url, options);
            if (new URL(url, location.href).pathname === '/chat/send') await new Promise((resolve) => { window.releaseSend = resolve; });
            return response;
        };
    }""")
    browser_page.get_by_test_id("message-input").fill("First submission")
    _send_only(browser_page)
    browser_page.wait_for_function("() => typeof window.releaseSend === 'function'")
    browser_page.get_by_test_id("message-input").fill("The next unsent draft")
    browser_page.evaluate("window.releaseSend()")
    expect(browser_page.get_by_test_id("message-input")).to_have_value("The next unsent draft")
    browser_page.wait_for_function(
        "() => document.querySelector('.jouzetsu-composer-form input[name=draft_revision]').value === '3'"
    )
    assert browser_server.state.chats[0].draft == "The next unsent draft"
    assert [message.content for message in browser_server.state.chats[0].messages] == ["First submission"]


def test_rejected_attachment_stays_available_for_explicit_retry(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    _open_chat_page(browser_page)
    browser_page.route(
        "**/chats/*/images",
        lambda route: route.fulfill(status=409, body="Shared draft changed"),
    )
    browser_page.get_by_test_id("image-upload-input").set_input_files(
        {"name": "keep-this.png", "mimeType": "image/png", "buffer": image_bytes()}
    )
    retained = browser_page.locator('[data-failed-attachments="true"]')
    expect(retained.get_by_role("link", name="keep-this.png")).to_be_visible()
    assert not browser_server.state.chats[0].draft_images
    browser_page.get_by_test_id("open-nav-button").click()
    browser_page.get_by_role("link", name="Jouzetsu home", exact=True).click()
    expect(browser_page).to_have_url(f"{browser_server.base_url}/chats/{browser_server.state.chats[0].id}")
    expect(browser_page.locator("#notice-area")).to_contain_text("Retry or discard unsaved attachments")
    expect(retained.get_by_role("link", name="keep-this.png")).to_be_visible()
    browser_page.unroute("**/chats/*/images")
    retained.get_by_role("button", name="Retry attachments", exact=True).click()
    expect(browser_page.get_by_test_id("remove-draft-image")).to_have_count(1)
    expect(retained).to_have_count(0)
    assert len(browser_server.state.chats[0].draft_images) == 1


def test_incoming_settings_preserve_focused_unsaved_form(
    browser_page: Page, browser_server: BrowserServer, chromium_browser: Browser
) -> None:
    _open_utility_page(browser_page, "/settings")
    prompt = browser_page.locator('#global-settings textarea[name="system_prompt"]')
    prompt.fill("Keep this unsaved prompt")
    browser_page.evaluate("window.originalSettings = document.getElementById('global-settings')")
    context = chromium_browser.new_context(base_url=browser_server.base_url)
    other = context.new_page()
    try:
        other.goto(browser_page.url)
        status = other.evaluate("""async () => {
            const token = document.querySelector('[data-csrf-token]').dataset.csrfToken;
            const response = await fetch('/settings/global/prompt', {method: 'POST', headers: {'X-Jouzetsu-CSRF': token, 'Content-Type': 'application/x-www-form-urlencoded'}, body: new URLSearchParams({system_prompt: 'Other saved prompt'})});
            return response.status;
        }""")
        assert status == 200
        browser_page.wait_for_function("() => document.getElementById('global-settings') !== window.originalSettings")
        expect(prompt).to_have_value("Keep this unsaved prompt")
        expect(prompt).to_be_focused()
        assert browser_server.state.config.generation.system_prompt == "Other saved prompt"
    finally:
        context.close()


def test_missing_original_renders_unavailable_placeholder(browser_page: Page, browser_server: BrowserServer) -> None:
    image = browser_server.state.images.store(image_bytes(), "missing-original.png")
    message = browser_server.state.chats[0].add_message("user", "Retained reference")
    message.images = (image,)
    browser_server.state.images.path_for(image).unlink()
    _open_chat_page(browser_page)
    placeholder = browser_page.get_by_text("Image unavailable: missing-original.png", exact=True)
    expect(placeholder).to_be_visible()
    placeholder.click()
    viewer = browser_page.get_by_role("dialog", name="Image viewer")
    expect(viewer.get_by_text("Image unavailable", exact=True)).to_be_visible()
    expect(viewer.get_by_role("link", name="Download")).to_be_hidden()
    assert message.images == (image,)


def test_send_uses_secure_fallback_when_random_uuid_is_unavailable(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    browser_page.add_init_script("Object.defineProperty(Crypto.prototype, 'randomUUID', {value: undefined});")
    _open_chat_page(browser_page)
    browser_page.get_by_test_id("message-input").fill("HTTP LAN submission")
    browser_page.get_by_test_id("send-message-button").click()
    expect(browser_page.get_by_text("Browser test reply", exact=True)).to_be_visible()
    assert len(browser_server.client.requests) == 1
    receipt = browser_server.state.chats[0].submissions[0]
    assert len(receipt.id) == 32
    assert int(receipt.id, 16) != 0


def test_continuous_typing_publishes_shared_drafts_without_a_pause(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    _open_chat_page(browser_page)
    browser_page.clock.install()
    browser_page.clock.pause_at("2030-01-01T00:00:00Z")
    for index in range(8):
        browser_page.get_by_test_id("message-input").fill(f"Continuous input {index}")
        browser_page.clock.run_for(100)
    browser_page.wait_for_function(
        "() => Number(document.querySelector('.jouzetsu-composer-form input[name=draft_revision]').value) > 0"
    )
    assert browser_server.state.chats[0].draft.startswith("Continuous input")


def test_slow_draft_requests_coalesce_continued_typing(browser_page: Page, browser_server: BrowserServer) -> None:
    _open_chat_page(browser_page)
    browser_page.clock.install()
    browser_page.clock.pause_at("2030-01-01T00:00:00Z")
    browser_page.evaluate("""() => {
        window.draftRequests = 0;
        const original = fetch.bind(window);
        window.fetch = async (url, options) => {
            if (new URL(url, location.href).pathname === '/chat/draft') {
                window.draftRequests += 1;
                if (window.draftRequests === 1) await new Promise((resolve) => { window.releaseDraft = resolve; });
            }
            return original(url, options);
        };
    }""")
    browser_page.get_by_test_id("message-input").fill("First pending draft")
    browser_page.clock.run_for(250)
    browser_page.wait_for_function("() => typeof window.releaseDraft === 'function'")
    for index in range(6):
        browser_page.get_by_test_id("message-input").fill(f"Latest draft {index}")
        browser_page.clock.run_for(250)
    browser_page.evaluate("window.releaseDraft()")
    browser_page.clock.resume()
    browser_page.wait_for_function(
        "() => document.querySelector('.jouzetsu-composer-form input[name=draft_revision]').value === '2'"
    )
    assert browser_server.state.chats[0].draft == "Latest draft 5"
    assert browser_page.evaluate("window.draftRequests") == 2


def test_manual_composer_keeps_scrolling_and_restores_height_after_refresh(browser_page: Page) -> None:
    _expose_event_source(browser_page)
    browser_page.set_viewport_size({"width": 412, "height": 844})
    _open_chat_page(browser_page)
    field = browser_page.get_by_test_id("message-input")
    handle = browser_page.get_by_test_id("composer-resize-handle")
    field.fill("Short draft")
    handle.press("End")
    manual_height = field.evaluate("input => input.clientHeight")
    field.fill("Line\n" * 80)
    _refresh_chat_from_event(browser_page)
    expect(field).to_have_css("overflow-y", "auto")
    assert field.evaluate("input => input.scrollHeight > input.clientHeight")
    browser_page.set_viewport_size({"width": 412, "height": 440})
    _wait_for_animation_frames(browser_page)
    assert field.evaluate("input => input.clientHeight") < manual_height
    browser_page.set_viewport_size({"width": 412, "height": 844})
    expect(field).to_have_js_property("clientHeight", manual_height)
    handle.press("Escape")
    field.fill("Short again")
    assert field.evaluate("input => input.clientHeight") < manual_height


@pytest.mark.parametrize("resized", [False, True])
@pytest.mark.parametrize("interaction", ["echo", "typing", "composition", "backspace"])
def test_delayed_draft_echo_keeps_mobile_keyboard_input_connected(
    chromium_browser: Browser,
    browser_server: BrowserServer,
    interaction: Literal["echo", "typing", "composition", "backspace"],
    resized: bool,
) -> None:
    with chromium_browser.new_context(
        base_url=browser_server.base_url,
        viewport={"width": 412, "height": 915},
        is_mobile=True,
        has_touch=True,
    ) as context:
        page = context.new_page()
        page.set_default_timeout(_BROWSER_ACTION_TIMEOUT_MS)
        _open_chat_page(page)
        if resized:
            page.get_by_test_id("composer-resize-handle").press("ArrowUp")
        _hold_next_response(page, "/fragments/chat/composer")
        input_field = page.get_by_test_id("message-input")
        input_field.fill("Mobile keyboard input")
        page.wait_for_function("() => typeof window.releaseResponse === 'function'")
        page.clock.install()
        page.clock.pause_at("2030-01-01T00:00:00Z")
        input_field.focus()
        if interaction == "composition":
            input_field.evaluate("""input => {
                input.dispatchEvent(new CompositionEvent('compositionstart', {bubbles: true, data: ''}));
                input.setRangeText(' composing', input.value.length, input.value.length, 'end');
                input.dispatchEvent(new InputEvent('input', {bubbles: true, data: ' composing', isComposing: true, inputType: 'insertCompositionText'}));
            }""")
        elif interaction == "backspace":
            page.keyboard.down("Backspace")
        elif interaction == "typing":
            page.keyboard.insert_text(" still typing")
        value = input_field.input_value()
        page.evaluate("""() => {
            window.keyboardInput = document.querySelector('[data-testid=message-input]');
            window.keyboardSelection = [keyboardInput.selectionStart, keyboardInput.selectionEnd];
            window.keyboardBlurred = false;
            window.inputValueWrites = 0;
            window.selectionWrites = 0;
            keyboardInput.addEventListener('blur', () => { window.keyboardBlurred = true; });
            const value = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value');
            Object.defineProperty(keyboardInput, 'value', {
                get() { return value.get.call(this); },
                set(text) { window.inputValueWrites += 1; value.set.call(this, text); },
            });
            const setSelection = keyboardInput.setSelectionRange.bind(keyboardInput);
            keyboardInput.setSelectionRange = (...args) => { window.selectionWrites += 1; setSelection(...args); };
            window.releaseResponse();
        }""")
        page.wait_for_function("() => document.getElementById('chat-fragment').dataset.draftRevision === '1'")
        assert page.evaluate("""() => (
            keyboardInput === document.querySelector('[data-testid=message-input]')
            && document.activeElement === keyboardInput && !keyboardBlurred
            && inputValueWrites === 0 && selectionWrites === 0
            && keyboardInput.selectionStart === keyboardSelection[0]
            && keyboardInput.selectionEnd === keyboardSelection[1]
        )""")
        expect(input_field).to_have_value(value)
        if interaction == "composition":
            input_field.evaluate(
                "input => input.dispatchEvent(new CompositionEvent('compositionend', {bubbles: true, data: ' composing'}))"
            )
            page.keyboard.insert_text(" finished")
            value += " finished"
        elif interaction == "backspace":
            for _ in range(6):
                page.keyboard.down("Backspace")
            page.keyboard.up("Backspace")
            value = value[:-6]
        else:
            page.keyboard.insert_text(" finished")
            value += " finished"
        expect(input_field).to_have_value(value)
        page.clock.resume()
        page.wait_for_function(
            "() => document.querySelector('.jouzetsu-composer-form input[name=draft_revision]').value === '2'"
        )
        assert browser_server.state.chats[0].draft == value


def _create_chat_in_background(page: Page) -> None:
    assert (
        page.evaluate("""async () => {
        const token = document.querySelector('[data-csrf-token]').dataset.csrfToken;
        const response = await fetch('/chats/new', {method: 'POST',
            headers: {'X-Jouzetsu-CSRF': token, 'HX-Request': 'true'}});
        return response.status;
    }""")
        == 200
    )


@pytest.mark.parametrize("viewport_width", [960, 390])
@pytest.mark.parametrize("select_current_chat", [False, True])
def test_selecting_a_chat_closes_navigation(
    browser_page: Page,
    browser_server: BrowserServer,
    viewport_width: int,
    select_current_chat: bool,
) -> None:
    """Selecting any chat dismisses navigation and makes the chat interactive."""

    browser_page.set_viewport_size({"width": viewport_width, "height": 844})
    first = browser_server.state.chats[0]
    _open_chat_page(browser_page)
    _create_chat_in_background(browser_page)
    selected = first if select_current_chat else browser_server.state.chats[0]
    browser_page.get_by_test_id("message-input").fill("Preserved draft")
    browser_page.get_by_test_id("open-nav-button").click()
    navigation = browser_page.locator("#navigation-panel")
    expect(navigation).to_have_class(re.compile(r"is-open"))

    browser_page.get_by_test_id(f"chat-item-{selected.id}").click()

    expect(browser_page).to_have_url(f"{browser_server.base_url}/chats/{selected.id}")
    expect(navigation).not_to_have_class(re.compile(r"is-open"))
    expect(navigation).to_have_attribute("aria-hidden", "true")
    expect(browser_page.locator("#chat-fragment")).to_have_attribute("data-chat-id", selected.id)
    expect(browser_page.locator("#chat-fragment")).not_to_have_attribute("inert")
    expect(browser_page.get_by_test_id("message-input")).to_be_editable()
    expect(browser_page.get_by_test_id("open-nav-button")).to_be_focused()
    assert first.draft == "Preserved draft"


@pytest.mark.parametrize("viewport_width", [960, 390])
def test_title_regeneration_stays_open_and_updates_the_title_field(
    browser_page: Page, browser_server: BrowserServer, viewport_width: int
) -> None:
    browser_page.set_viewport_size({"width": viewport_width, "height": 844})
    chat = browser_server.state.chats[0]
    _ = chat.add_message("user", "Discuss the northern lights")
    _ = chat.add_message("assistant", "Auroras are caused by charged particles.")
    transcript = [message.to_dict() for message in chat.messages]
    gate = Event()
    browser_server.client.completion_gate = gate
    browser_server.client.response_content = "Northern Lights Explained"
    _open_chat_page(browser_page)
    browser_page.get_by_test_id("message-input").fill("Unsent draft")
    browser_page.get_by_test_id("open-settings-button").click()
    button = browser_page.get_by_test_id("regenerate-chat-title-button")
    title = browser_page.get_by_test_id("rename-chat-input")
    try:
        expect(button).to_be_enabled()
        title.fill("An edited title")
        button.click()
        expect(button).to_have_attribute("aria-busy", "true")
        expect(button).to_be_disabled()
        expect(browser_page.locator("article.is-streaming")).to_have_count(0)
        expect(browser_page.locator("[data-streaming-pending]")).to_have_count(0)
        expect(title).to_have_value("An edited title")
        expect(browser_page.locator("#settings-panel")).to_have_class(re.compile(r"is-open"))
        assert len(browser_server.client.requests) == 1
        assert [message.content for message in browser_server.client.requests[0].messages[1:-1]] == [
            message.content for message in chat.messages
        ]
        gate.set()
        expect(title).to_have_value("Northern Lights Explained")
        expect(button).to_be_enabled()
        expect(button).to_have_attribute("aria-busy", "false")
        assert [message.to_dict() for message in chat.messages] == transcript
        browser_page.keyboard.press("Escape")
        expect(browser_page.get_by_test_id("active-chat-title")).to_have_text("Northern Lights Explained")
        expect(browser_page.get_by_test_id("message-input")).to_have_value("Unsent draft")
    finally:
        gate.set()


def test_repeated_title_click_does_not_queue_duplicate_generation(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    chat = browser_server.state.chats[0]
    _ = chat.add_message("user", "Hello")
    _open_chat_page(browser_page)
    browser_page.evaluate("""() => {
        const original = fetch.bind(window);
        window.titleRequests = 0;
        window.fetch = async (url, options) => {
            const response = await original(url, options);
            if (new URL(url, location.href).pathname.endsWith('/generate-title')) {
                window.titleRequests += 1;
                if (window.titleRequests === 1) {
                    await new Promise(resolve => { window.releaseTitle = resolve; });
                }
            }
            return response;
        };
    }""")
    browser_page.get_by_test_id("open-settings-button").click()
    button = browser_page.get_by_test_id("regenerate-chat-title-button")
    button.click()
    browser_page.wait_for_function("() => typeof window.releaseTitle === 'function'")
    button.click()
    browser_page.evaluate("window.releaseTitle()")
    browser_page.wait_for_function(
        "() => !document.querySelector('#settings-panel form[action$=rename]').dataset.liveSaving"
    )
    _wait_for_animation_frames(browser_page)
    assert browser_page.evaluate("window.titleRequests") == 1
    assert len(browser_server.client.requests) == 1


def test_enter_in_title_field_renames_without_generating(browser_page: Page, browser_server: BrowserServer) -> None:
    chat = browser_server.state.chats[0]
    _ = chat.add_message("user", "Hello")
    _open_chat_page(browser_page)
    browser_page.get_by_test_id("open-settings-button").click()
    title = browser_page.get_by_test_id("rename-chat-input")
    title.fill("My manual title")
    with browser_page.expect_response(lambda response: response.url.endswith(f"/chats/{chat.id}/rename")):
        title.press("Enter")
    expect(browser_page.get_by_test_id("active-chat-title")).to_have_text("My manual title")
    assert chat.title_source is ChatTitleSource.MANUAL
    assert not browser_server.client.requests


def test_automatic_title_follows_the_completed_first_reply(browser_page: Page, browser_server: BrowserServer) -> None:
    chat = browser_server.state.chats[0]
    chat.title = "New chat"
    chat.title_source = ChatTitleSource.AUTO
    reply_gate, title_gate = Event(), Event()
    browser_server.client.completion_gate = reply_gate
    browser_server.client.response_content = "Auroras are caused by charged particles."
    _open_chat_page(browser_page)
    try:
        browser_page.get_by_test_id("message-input").fill("Explain the northern lights")
        browser_page.get_by_test_id("send-message-button").click()
        expect(browser_page.locator("article.is-streaming")).to_contain_text("charged particles")
        assert len(browser_server.client.requests) == 1
        browser_server.client.response_content = "Northern Lights Explained"
        browser_server.client.completion_gate = title_gate
        reply_gate.set()
        browser_page.get_by_test_id("open-settings-button").click()
        expect(browser_page.get_by_test_id("regenerate-chat-title-button")).to_have_attribute("aria-busy", "true")
        assert len(chat.messages) == 2
        assert chat.messages[-1].content == "Auroras are caused by charged particles."
        title_gate.set()
        expect(browser_page.get_by_test_id("rename-chat-input")).to_have_value("Northern Lights Explained")
        assert len(chat.messages) == 2
        assert len(browser_server.client.requests) == 2
    finally:
        reply_gate.set()
        title_gate.set()


def test_navigation_cannot_retain_another_chats_dirty_settings(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    first = browser_server.state.chats[0]
    _open_chat_page(browser_page)
    _create_chat_in_background(browser_page)
    second = browser_server.state.chats[0]
    assert first is not second
    browser_page.get_by_test_id("open-settings-button").click()
    browser_page.get_by_test_id("active-chat-prompt").fill("Unsaved first-chat prompt")
    browser_page.keyboard.press("Escape")
    browser_page.get_by_test_id("open-nav-button").click()
    browser_page.locator(f'a[href="/chats/{second.id}"]').click()
    expect(browser_page).to_have_url(f"{browser_server.base_url}/chats/{second.id}")
    browser_page.wait_for_function(
        "id => document.getElementById('settings-panel').dataset.chatId === id",
        arg=second.id,
    )
    browser_page.keyboard.press("Escape")
    browser_page.get_by_test_id("open-settings-button").click()
    expect(browser_page.get_by_test_id("active-chat-prompt")).to_have_value("")
    assert not first.system_prompt and not second.system_prompt


def test_panel_refresh_repeats_when_a_newer_change_arrives_during_fetch(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    chat = browser_server.state.chats[0]
    message = chat.add_message("user", "Original")
    _open_chat_page(browser_page)
    browser_page.evaluate("""() => {
        const original = fetch.bind(window);
        window.fetch = async (url, options) => {
            const response = await original(url, options);
            if (new URL(url, location.href).pathname === '/fragments/settings' && !window.heldSettings) {
                window.heldSettings = true;
                await new Promise((resolve) => { window.releaseSettings = resolve; });
            }
            return response;
        };
    }""")
    _edit_message_in_background(browser_page, message.id, "First committed change")
    browser_page.wait_for_function("() => typeof window.releaseSettings === 'function'")
    _wait_for_message_text(browser_page, message.id, "First committed change")
    _edit_message_in_background(browser_page, message.id, "Second committed change")
    _wait_for_message_text(browser_page, message.id, "Second committed change")
    browser_page.evaluate("window.releaseSettings()")
    browser_page.wait_for_function(
        "revision => document.querySelector('#settings-panel input[name=revision]').value === revision",
        arg=str(chat.revision),
    )


def test_delayed_send_acknowledgement_does_not_reverse_chat_navigation(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    first = browser_server.state.chats[0]
    _open_chat_page(browser_page)
    _create_chat_in_background(browser_page)
    second = browser_server.state.chats[0]
    browser_page.evaluate("""() => {
        const original = fetch.bind(window);
        window.fetch = async (url, options) => {
            const response = await original(url, options);
            if (new URL(url, location.href).pathname === '/chat/send') {
                await new Promise((resolve) => { window.releaseSend = resolve; });
                window.sendAcknowledged = true;
            }
            if (new URL(url, location.href).pathname === '/fragments/chat' && window.sendAcknowledged) window.acknowledgementRefreshed = true;
            return response;
        };
    }""")
    browser_page.get_by_test_id("message-input").fill("Save in first chat")
    _send_only(browser_page)
    browser_page.wait_for_function("() => typeof window.releaseSend === 'function'")
    browser_page.get_by_test_id("open-nav-button").click()
    browser_page.locator(f'a[href="/chats/{second.id}"]').click()
    browser_page.wait_for_function(
        "id => document.getElementById('chat-fragment').dataset.chatId === id",
        arg=second.id,
    )
    browser_page.evaluate("window.releaseSend()")
    browser_page.wait_for_function("() => window.acknowledgementRefreshed === true")
    expect(browser_page).to_have_url(f"{browser_server.base_url}/chats/{second.id}")
    assert [message.content for message in first.messages] == ["Save in first chat"]
    assert not second.messages


def test_refreshed_settings_page_retains_home_navigation(browser_page: Page) -> None:
    _open_utility_page(browser_page, "/settings")
    assert (
        browser_page.evaluate("""async () => {
        window.originalDialog = document.getElementById('global-settings');
        const token = document.querySelector('[data-csrf-token]').dataset.csrfToken;
        const response = await fetch('/settings/global/prompt', {method: 'POST',
            headers: {'X-Jouzetsu-CSRF': token, 'Content-Type': 'application/x-www-form-urlencoded'},
            body: new URLSearchParams({system_prompt: 'Refresh the dialog'})});
        return response.status;
    }""")
        == 200
    )
    browser_page.wait_for_function("() => document.getElementById('global-settings') !== window.originalDialog")
    expect(browser_page.locator('#global-settings textarea[name="system_prompt"]')).to_have_value("Refresh the dialog")
    browser_page.get_by_role("link", name="Jouzetsu home", exact=True).click()
    expect(browser_page.get_by_test_id("launch-chats-link")).to_be_visible()


@pytest.mark.parametrize("pending", ["draft", "images"])
def test_chat_home_navigation_waits_for_pending_changes(
    browser_page: Page, browser_server: BrowserServer, pending: Literal["draft", "images"]
) -> None:
    _open_chat_page(browser_page)
    chat = browser_server.state.chats[0]
    browser_page.evaluate(
        """pending => {
            const original = window.fetch.bind(window);
            const blocked = new Promise(resolve => { window.releasePendingChange = resolve; });
            window.fetch = async (url, options) => {
                if (new URL(url, location.href).pathname.endsWith(`/${pending}`)) {
                    window.pendingChangeStarted = true;
                    await blocked;
                }
                return original(url, options);
            };
        }""",
        pending,
    )
    browser_page.get_by_test_id("message-input").fill("Keep my unsent draft")
    if pending == "images":
        browser_page.get_by_test_id("image-upload-input").set_input_files(
            {"name": "pending.png", "mimeType": "image/png", "buffer": image_bytes()}
        )
    browser_page.wait_for_function("() => window.pendingChangeStarted === true")
    browser_page.get_by_test_id("open-nav-button").click()
    browser_page.get_by_role("link", name="Jouzetsu home", exact=True).click(no_wait_after=True)
    _wait_for_animation_frames(browser_page)
    expect(browser_page).to_have_url(f"{browser_server.base_url}/chats/{chat.id}")
    with browser_page.expect_navigation(wait_until="load"):
        browser_page.evaluate("window.releasePendingChange()")
    expect(browser_page.get_by_test_id("launch-chats-link")).to_be_visible()
    browser_page.goto(f"/chats/{chat.id}")
    expect(browser_page.get_by_test_id("message-input")).to_have_value("Keep my unsent draft")
    expect(browser_page.get_by_test_id("remove-draft-image")).to_have_count(int(pending == "images"))


@pytest.mark.parametrize("with_image", [False, True])
def test_home_navigation_saves_changes_added_while_waiting(
    browser_page: Page, browser_server: BrowserServer, with_image: bool
) -> None:
    _open_chat_page(browser_page)
    chat = browser_server.state.chats[0]
    browser_page.evaluate("""() => {
        const original = window.fetch.bind(window);
        const initial = new Promise(resolve => { window.releaseInitialSave = resolve; });
        const latest = new Promise(resolve => { window.releaseLatestChanges = resolve; });
        window.fetch = async (url, options) => {
            const path = new URL(url, location.href).pathname;
            if (path === '/chat/draft') {
                const first = new URLSearchParams(options.body).get('draft') === 'Initial draft';
                if (first) { window.initialSaveStarted = true; await initial; }
                else { window.latestSaveStarted = true; await latest; }
            } else if (path.endsWith('/images')) await latest;
            return original(url, options);
        };
    }""")
    browser_page.get_by_test_id("message-input").fill("Initial draft")
    browser_page.get_by_test_id("open-nav-button").click()
    browser_page.get_by_role("link", name="Jouzetsu home", exact=True).click()
    browser_page.wait_for_function("() => window.initialSaveStarted === true")
    browser_page.get_by_role("button", name="Close chats", exact=True).click()
    browser_page.get_by_test_id("message-input").fill("Latest draft")
    if with_image:
        browser_page.get_by_test_id("image-upload-input").set_input_files(
            {"name": "latest.png", "mimeType": "image/png", "buffer": image_bytes()}
        )
    browser_page.evaluate("window.releaseInitialSave()")
    browser_page.wait_for_function("() => window.latestSaveStarted === true")
    _wait_for_animation_frames(browser_page)
    expect(browser_page).to_have_url(f"{browser_server.base_url}/chats/{chat.id}")
    with browser_page.expect_navigation(wait_until="load"):
        browser_page.evaluate("window.releaseLatestChanges()")
    expect(browser_page.get_by_test_id("launch-chats-link")).to_be_visible()
    browser_page.goto(f"/chats/{chat.id}")
    expect(browser_page.get_by_test_id("message-input")).to_have_value("Latest draft")
    expect(browser_page.get_by_test_id("remove-draft-image")).to_have_count(int(with_image))


def test_draft_preservation_rejects_a_missing_composer(browser_page: Page) -> None:
    _open_chat_page(browser_page)
    result = browser_page.evaluate("""async () => {
        const { DraftController } = await import('/static/app/drafts.js');
        let draft = {chatId: 'missing-composer', value: 'Unsaved text', revision: 0};
        let error = '';
        const drafts = new DraftController(() => draft, message => { error = message; });
        drafts.handleInput();
        draft = null;
        return {preserved: await drafts.flush(), dirty: drafts.isDirty, error};
    }""")
    assert result == {"preserved": False, "dirty": True, "error": "Could not save the current draft"}


def test_invalid_draft_receipt_keeps_the_local_edit_for_retry(browser_page: Page) -> None:
    _open_chat_page(browser_page)
    browser_page.route("**/chat/draft", lambda route: route.fulfill(json={"draft_revision": "invalid"}), times=1)
    message = browser_page.get_by_test_id("message-input")
    revision = browser_page.locator('.jouzetsu-composer-form [name="draft_revision"]')
    original = revision.input_value()
    message.fill("Keep this edit")
    notice = browser_page.locator("#notice-area")
    expect(notice).to_contain_text("Could not save the current draft")
    expect(revision).to_have_value(original)
    expect(message).to_have_value("Keep this edit")
    with browser_page.expect_response("**/chat/draft") as saved:
        notice.get_by_role("button", name="Retry").click()
    assert saved.value.ok
    expect(revision).to_have_value(str(saved.value.json()["draft_revision"]))
    browser_page.reload()
    expect(message).to_have_value("Keep this edit")


def test_chat_home_navigation_retains_a_rejected_draft(browser_page: Page, browser_server: BrowserServer) -> None:
    _open_chat_page(browser_page)
    browser_page.route("**/chat/draft", lambda route: route.fulfill(status=409, body="Draft changed elsewhere"))
    browser_page.get_by_test_id("message-input").fill("Keep my conflicting draft")
    browser_page.get_by_test_id("open-nav-button").click()
    browser_page.get_by_role("link", name="Jouzetsu home", exact=True).click()
    expect(browser_page.locator("#notice-area")).to_contain_text("Draft changed elsewhere")
    expect(browser_page).to_have_url(f"{browser_server.base_url}/chats/{browser_server.state.chats[0].id}")
    browser_page.get_by_role("button", name="Close chats", exact=True).click()
    expect(browser_page.get_by_test_id("message-input")).to_have_value("Keep my conflicting draft")


def test_chat_home_link_supports_opening_a_new_tab(browser_page: Page, browser_server: BrowserServer) -> None:
    _open_chat_page(browser_page)
    browser_page.get_by_test_id("open-nav-button").click()
    with browser_page.context.expect_page() as opened:
        browser_page.get_by_role("link", name="Jouzetsu home", exact=True).click(modifiers=["ControlOrMeta"])
    popup = opened.value
    try:
        expect(popup.get_by_test_id("launch-chats-link")).to_be_visible()
        expect(browser_page).to_have_url(f"{browser_server.base_url}/chats/{browser_server.state.chats[0].id}")
    finally:
        popup.close()


def test_access_refresh_preserves_selected_log_and_scroll(browser_page: Page, browser_server: BrowserServer) -> None:
    log_directory = browser_server.state.config.log_directory
    log_directory.mkdir(parents=True, exist_ok=True)
    (log_directory / "middle.log").write_text("First log\n", encoding="utf-8")
    (log_directory / "z-last.log").write_text("Line in selected log\n" * 2_000, encoding="utf-8")
    _open_utility_page(browser_page, "/access?tab=logs")
    selected = browser_page.get_by_role("tab", name="z-last.log", exact=True)
    selected.click()
    expect(selected).to_have_attribute("aria-selected", "true")
    output = browser_page.get_by_role("tabpanel", name="z-last.log", exact=True).locator("pre")
    output_id = output.get_attribute("id")
    assert output_id
    # A live update can replace the element between resolving a locator and running its callback.
    assert (
        browser_page.evaluate(
            """id => {
        const output = document.getElementById(id);
        output.scrollTop = 123;
        return output.scrollTop;
    }""",
            output_id,
        )
        == 123
    )
    # A newly discovered file changes the ordering without changing the selected file.
    (log_directory / "a-new.log").write_text("New log\n", encoding="utf-8")
    _refresh_utility_in_background(browser_page)
    expect(selected).to_have_attribute("aria-selected", "true")
    expect(output).to_be_visible()
    assert browser_page.evaluate("id => document.getElementById(id).scrollTop", output_id) == 123
    expect(browser_page).to_have_url(f"{browser_server.base_url}/access?tab=logs")


def test_access_refresh_keeps_expansion_with_its_device(browser_page: Page, browser_server: BrowserServer) -> None:
    devices = browser_server.state.config.access.devices
    first, second = "dvc_expansionfirst", "dvc_expansionsecond"
    devices[first] = DeviceAccessSettings(
        access_allowed=True, label="First device", last_seen_at="2026-12-12T12:00:00Z"
    )
    devices[second] = DeviceAccessSettings(
        access_allowed=True, label="Second device", last_seen_at="2026-12-11T12:00:00Z"
    )
    _open_utility_page(browser_page, "/access")
    expanded = browser_page.get_by_test_id(f"device-card-toggle-{first}")
    expanded.click()
    devices[second].last_seen_at = "2026-12-13T12:00:00Z"
    _refresh_utility_in_background(browser_page)
    expect(expanded.locator("..")).to_have_js_property("open", True)
    expect(browser_page.get_by_test_id(f"device-card-toggle-{second}").locator("..")).to_have_js_property("open", False)


def test_utility_refresh_restores_the_direction_of_a_text_selection(browser_page: Page) -> None:
    _open_utility_page(browser_page, "/settings")
    prompt = browser_page.get_by_test_id("global-prompt")
    prompt.evaluate("""field => {
        field.value = 'Original prompt';
        field.focus();
        field.setSelectionRange(1, 7, 'backward');
    }""")

    _refresh_utility_in_background(browser_page)

    expect(prompt).to_have_value("Background refresh")
    expect(prompt).to_be_focused()
    expect(prompt).to_have_js_property("selectionStart", 1)
    expect(prompt).to_have_js_property("selectionEnd", 7)
    expect(prompt).to_have_js_property("selectionDirection", "backward")


def test_utility_refresh_coalesces_overlapping_updates(browser_page: Page) -> None:
    browser_page.add_init_script("delete window.EventSource;")
    _open_utility_page(browser_page, "/settings")
    expect(browser_page.locator("#global-settings")).to_be_visible()
    result = browser_page.evaluate("""async () => {
        const { ChatController } = await import('/static/app/chat.js');
        const { PanelController } = await import('/static/app/panels.js');
        const { NoticeController } = await import('/static/app/notices.js');
        const controller = new ChatController({panels: new PanelController(), notices: new NoticeController()});
        const original = window.fetch.bind(window);
        let release;
        const blocked = new Promise(resolve => { release = resolve; });
        let requests = 0;
        let inFlight = 0;
        let maximumInFlight = 0;
        window.fetch = async (url, options) => {
            if (new URL(url, location.href).pathname !== '/fragments/global') return original(url, options);
            const request = ++requests;
            maximumInFlight = Math.max(maximumInFlight, ++inFlight);
            try {
                const response = await original(url, options);
                if (request === 1) await blocked;
                return response;
            } finally { inFlight -= 1; }
        };
        try {
            const first = controller.refreshSettings();
            const burst = Array.from({length: 10}, () => controller.refreshSettings());
            release();
            await Promise.all([first, ...burst]);
            return {requests, maximumInFlight, inFlight};
        } finally { window.fetch = original; }
    }""")
    assert result == {"requests": 2, "maximumInFlight": 1, "inFlight": 0}


@pytest.mark.parametrize("invalidate_pending", [False, True])
def test_utility_refresh_updates_while_queued_and_discards_invalidated_snapshots(
    browser_page: Page, invalidate_pending: bool
) -> None:
    browser_page.add_init_script("delete window.EventSource;")
    _open_utility_page(browser_page, "/settings")
    result = browser_page.evaluate(
        """async invalidatePending => {
        const { ChatController } = await import('/static/app/chat.js');
        const { PanelController } = await import('/static/app/panels.js');
        const { NoticeController } = await import('/static/app/notices.js');
        const controller = new ChatController({panels: new PanelController(), notices: new NoticeController()});
        const original = window.fetch.bind(window);
        let releaseFirst;
        let releaseSecond;
        let releaseThird;
        let secondStarted;
        let thirdStarted;
        const firstBlocked = new Promise(resolve => { releaseFirst = resolve; });
        const secondBlocked = new Promise(resolve => { releaseSecond = resolve; });
        const thirdBlocked = new Promise(resolve => { releaseThird = resolve; });
        const nextStarted = new Promise(resolve => { secondStarted = resolve; });
        const latestStarted = new Promise(resolve => { thirdStarted = resolve; });
        let requests = 0;
        window.fetch = async (url, options) => {
            if (new URL(url, location.href).pathname !== '/fragments/global') return original(url, options);
            const request = ++requests;
            const response = await original(url, options);
            const markup = await response.text();
            if (request === 1) await firstBlocked;
            else if (request === 2) { secondStarted(); await secondBlocked; }
            else { thirdStarted(); await thirdBlocked; }
            return new Response(markup.replace('id="global-settings"',
                `id="global-settings" data-refresh-sequence="${request}"`));
        };
        try {
            let pendingCompleted = false;
            let queuedCompleted = false;
            const pending = controller.refreshSettings().then(() => { pendingCompleted = true; });
            const queued = controller.refreshSettings(invalidatePending).then(() => { queuedCompleted = true; });
            releaseFirst();
            await nextStarted;
            const intermediate = document.getElementById('global-settings').dataset.refreshSequence || null;
            const latest = controller.refreshSettings();
            releaseSecond();
            await latestStarted;
            const completedBeforeLatest = pendingCompleted && queuedCompleted;
            releaseThird();
            await Promise.all([pending, queued, latest]);
            return {intermediate, completedBeforeLatest,
                final: document.getElementById('global-settings').dataset.refreshSequence};
        } finally { window.fetch = original; }
    }""",
        invalidate_pending,
    )
    assert result == {
        "intermediate": None if invalidate_pending else "1",
        "completedBeforeLatest": True,
        "final": "3",
    }


def test_storage_warning_survives_transient_notice_updates(browser_page: Page, browser_server: BrowserServer) -> None:
    storage = browser_server.state.storage
    (storage.directory / "damaged.json").write_text("{broken", encoding="utf-8")
    storage.load_all()
    _open_chat_page(browser_page)
    warning = browser_page.locator('[data-storage-warning="true"]')
    expect(warning).to_contain_text("1 chat files")
    browser_page.get_by_test_id("message-input").fill("Save with warning visible")
    browser_page.get_by_test_id("send-message-button").click()
    expect(browser_page.get_by_text("Browser test reply", exact=True)).to_be_visible()
    # Dismissing ordinary feedback must not erase the recovery warning.
    browser_page.evaluate("""async () => {
        const { NoticeController } = await import('/static/app/notices.js');
        const notices = new NoticeController();
        notices.announce('Temporary feedback');
        notices.dismiss();
    }""")
    expect(warning).to_be_visible()


@pytest.mark.parametrize("with_image", (False, True))
def test_lost_send_response_can_retry_the_same_submission(
    browser_page: Page, browser_server: BrowserServer, with_image: bool
) -> None:
    _open_chat_page(browser_page)
    if with_image:
        browser_page.get_by_test_id("image-upload-input").set_input_files(
            {"name": "retry.png", "mimeType": "image/png", "buffer": image_bytes()}
        )
        expect(browser_page.get_by_test_id("remove-draft-image")).to_have_count(1)
    browser_page.evaluate("""() => {
        const original = fetch.bind(window);
        window.fetch = async (url, options) => {
            const response = await original(url, options);
            if (new URL(url, location.href).pathname === '/chat/send' && !window.lostSend) {
                window.lostSend = true;
                throw new TypeError('Controlled lost acknowledgement');
            }
            return response;
        };
    }""")
    browser_page.get_by_test_id("message-input").fill("Retry this accepted submission")
    _send_only(browser_page)
    expect(browser_page.locator("#notice-area")).to_contain_text("Could not save this change")
    browser_page.wait_for_function("() => document.getElementById('chat-fragment').dataset.revision === '1'")
    expect(browser_page.get_by_test_id("message-input")).to_have_value("Retry this accepted submission")
    expect(browser_page.get_by_test_id("remove-draft-image")).to_have_count(1 if with_image else 0)
    _send_only(browser_page)
    expect(browser_page.get_by_test_id("message-input")).to_have_value("")
    chat = browser_server.state.chats[0]
    assert len(chat.messages) == len(chat.submissions) == 1
    assert len(chat.messages[0].images) == int(with_image)
    assert not browser_server.client.requests


@pytest.mark.parametrize("pinned", [False, True])
def test_chat_history_and_reload_restore_browser_scroll_positions(
    browser_page: Page, browser_server: BrowserServer, pinned: bool
) -> None:
    _seed_scrollable_transcript(browser_server)
    _open_chat_page(browser_page)
    first_url = browser_page.url
    first_id = browser_server.state.chats[0].id
    _create_chat_in_background(browser_page)
    second = browser_server.state.chats[0]
    maximum = _scroll_metrics(browser_page)["maximum"]
    expected_top = maximum if pinned else maximum * 0.3
    _set_message_scroll_top(browser_page, expected_top)
    browser_page.get_by_test_id("open-nav-button").click()
    browser_page.locator(f'a[href="/chats/{second.id}"]').click()
    fragment = browser_page.locator("#chat-fragment")
    expect(fragment).to_have_attribute("data-chat-id", second.id)
    browser_page.set_viewport_size({"width": 390, "height": 720})
    for navigate in (browser_page.go_back, browser_page.reload):
        navigate()
        expect(browser_page).to_have_url(first_url)
        expect(fragment).to_have_attribute("data-chat-id", first_id)
        _wait_for_animation_frames(browser_page)
        metrics = _scroll_metrics(browser_page)
        assert metrics["maximum"] > maximum
        expected = metrics["maximum"] if pinned else expected_top
        assert abs(metrics["top"] - expected) <= _SCROLL_RESTORE_TOLERANCE_PX


def test_appearance_changes_refresh_another_browsers_styles(
    browser_page: Page, browser_server: BrowserServer, chromium_browser: Browser
) -> None:
    _open_chat_page(browser_page)
    context = chromium_browser.new_context(base_url=browser_server.base_url)
    other = context.new_page()
    other.set_default_timeout(_BROWSER_ACTION_TIMEOUT_MS)
    try:
        _open_utility_page(other, "/settings?tab=appearance")
        other.get_by_test_id("theme-user-accent-color").fill("#22bbdd")
        other.get_by_test_id("appearance-dark-mode").uncheck()
        with other.expect_navigation():
            other.get_by_test_id("save-global-appearance-button").click()
        expect(browser_page.locator("body")).to_have_css("background-color", "rgb(255, 255, 255)")
        expect(browser_page.locator(".jouzetsu-composer-primary")).to_have_css("background-color", "rgb(34, 187, 221)")
    finally:
        context.close()


def test_two_browsers_reject_stale_backend_settings_without_losing_edits(
    browser_page: Page, browser_server: BrowserServer, chromium_browser: Browser
) -> None:
    configured = browser_server.state.config.backends.backends[0]
    path = f"/settings/backends/{configured.id}/save"
    context = chromium_browser.new_context(base_url=browser_server.base_url)
    other = context.new_page()
    other.set_default_timeout(_BROWSER_ACTION_TIMEOUT_MS)
    try:
        for page in (browser_page, other):
            page.goto("/backends")
            page.locator(f"#backend-settings-{configured.id} > summary").click()
        form_a = browser_page.locator(f'form[action="{path}"]')
        form_b = other.locator(f'form[action="{path}"]')
        token = form_b.locator('[name="backend_fingerprint"]').input_value()
        form_a.locator('[name="name"]').fill("First browser saved")
        form_b.locator('[name="name"]').fill("Second browser unsaved")
        with browser_page.expect_response(lambda response: response.url.endswith(path)) as accepted:
            form_a.get_by_role("button", name="Save backend", exact=True).click()
        assert accepted.value.status == 200
        expect(other.get_by_test_id(f"backends-settings-{configured.id}-tab")).to_contain_text("First browser saved")
        expect(form_b.locator('[name="backend_fingerprint"]')).to_have_value(token)
        with other.expect_response(lambda response: response.url.endswith(path)) as rejected:
            form_b.get_by_role("button", name="Save backend", exact=True).click()
        assert rejected.value.status == 409
        expect(other.locator("#backends-settings [data-dialog-feedback]").first).to_contain_text("changed elsewhere")
        expect(form_b.locator('[name="name"]')).to_have_value("Second browser unsaved")
        assert browser_server.state.config.backends.backend(configured.id).name == "First browser saved"
        loaded = ConfigStore.for_paths(browser_server.state.config.paths).load()
        assert loaded.backends.backend(configured.id).name == "First browser saved"
        expect(form_a.locator('[name="backend_fingerprint"]')).not_to_have_value(token)
        form_a.locator('[name="name"]').fill("Subsequent valid edit")
        with browser_page.expect_response(lambda response: response.url.endswith(path)) as valid:
            form_a.get_by_role("button", name="Save backend", exact=True).click()
        assert valid.value.status == 200
        expect(form_b.locator('[name="name"]')).to_have_value("Second browser unsaved")
        assert browser_server.state.config.backends.backend(configured.id).name == "Subsequent valid edit"
    finally:
        context.close()


def test_chats_workspace_restores_independent_browser_selections(
    browser_page: Page, browser_server: BrowserServer, chromium_browser: Browser
) -> None:
    first = browser_server.state.chats[0]
    message = first.add_message("user", "First chat")
    _open_chat_page(browser_page)
    first_url = browser_page.url
    context = chromium_browser.new_context(base_url=browser_server.base_url)
    other = context.new_page()
    other.set_default_timeout(_BROWSER_ACTION_TIMEOUT_MS)
    try:
        _open_chat_page(other)
        _create_chat_in_background(browser_page)
        second = browser_server.state.chats[0]
        browser_page.get_by_test_id("open-nav-button").click()
        browser_page.locator(f'a[href="/chats/{second.id}"]').click()
        browser_page.wait_for_function(
            "id => document.getElementById('chat-fragment').dataset.chatId === id",
            arg=second.id,
        )
        second_url = browser_page.url
        _edit_message_in_background(other, message.id, "Make the first chat globally newest")
        assert browser_server.state.chats[0] is first
        for page, expected in ((browser_page, second_url), (other, first_url)):
            page.goto("/characters")
            page.goto("/")
            page.get_by_test_id("launch-chats-link").click()
            expect(page).to_have_url(expected)
            page.reload()
            expect(page).to_have_url(expected)
            page.goto("/chats")
            expect(page).to_have_url(expected)
        _delete_current_chat_in_background(browser_page)
        browser_page.goto("/chats")
        expect(browser_page).to_have_url(first_url)
        expect(other).to_have_url(first_url)
    finally:
        context.close()


def _resource_count(page: Page, path: str) -> int:
    return int(
        page.evaluate(
            "path => performance.getEntriesByType('resource').filter(e => new URL(e.name).pathname === path).length",
            path,
        )
    )


def test_long_transcript_draft_updates_only_refresh_composers(
    browser_page: Page, browser_server: BrowserServer, chromium_browser: Browser
) -> None:
    _seed_transcript(browser_server, 80, _LONG_MESSAGE)
    _open_chat_page(browser_page)
    context = chromium_browser.new_context(base_url=browser_server.base_url)
    other = context.new_page()
    other.set_default_timeout(_BROWSER_ACTION_TIMEOUT_MS)
    try:
        _open_chat_page(other)
        for page in (browser_page, other):
            page.evaluate("""() => {
                performance.clearResourceTimings();
                window.transcriptMutations = 0;
                new MutationObserver((changes) => { window.transcriptMutations += changes.length; })
                    .observe(document.getElementById('message-list'), {subtree: true, childList: true, attributes: true, characterData: true});
            }""")
        for index in range(3):
            value = f"Composer-only draft {index}"
            browser_page.get_by_test_id("message-input").fill(value)
            expect(other.get_by_test_id("message-input")).to_have_value(value)
        expect(browser_page.get_by_test_id("message-input")).to_be_focused()
        other.get_by_test_id("image-upload-input").set_input_files(
            {"name": "shared.png", "mimeType": "image/png", "buffer": image_bytes()}
        )
        for page in (browser_page, other):
            expect(page.get_by_test_id("remove-draft-image")).to_have_count(1)
        browser_page.route("**/chat/draft", lambda route: route.fulfill(status=503))
        browser_page.get_by_test_id("message-input").fill("Keep my unsaved local text")
        expect(browser_page.locator("#notice-area")).to_contain_text("Could not save")
        other.get_by_test_id("message-input").fill("Newer shared text")
        browser_page.wait_for_function("() => document.getElementById('chat-fragment').dataset.draftRevision === '5'")
        expect(browser_page.get_by_test_id("message-input")).to_have_value("Keep my unsaved local text")
        browser_page.unroute("**/chat/draft")
        browser_page.get_by_test_id("message-input").fill("Keep my rejected correction")
        expect(browser_page.locator("#notice-area")).to_contain_text("changed elsewhere")
        expect(browser_page.get_by_test_id("remove-draft-image")).to_have_count(1)
        for page in (browser_page, other):
            assert page.evaluate("window.transcriptMutations") == 0
            assert _resource_count(page, "/fragments/chat") == 0
            assert _resource_count(page, "/fragments/chat/composer") > 0
        assert len(browser_server.state.chats[0].messages) == 160
    finally:
        context.close()


def test_focused_draft_refresh_preserves_running_generation_status(
    browser_page: Page, browser_server: BrowserServer, chromium_browser: Browser
) -> None:
    gate = _configure_paused_streaming_response(browser_server)
    context = chromium_browser.new_context(base_url=browser_server.base_url)
    other = context.new_page()
    other.set_default_timeout(_BROWSER_ACTION_TIMEOUT_MS)
    try:
        _open_chat_page(browser_page)
        browser_page.get_by_test_id("message-input").fill("Generate while drafting")
        browser_page.get_by_test_id("send-message-button").click()
        expect(browser_page.locator("article.is-streaming")).to_be_visible()
        _open_chat_page(other)
        other.get_by_test_id("message-input").fill("Draft during held generation")
        expect(browser_page.get_by_test_id("message-input")).to_have_value("Draft during held generation")
        for page in (browser_page, other):
            expect(page.get_by_test_id("stop-generation-button")).to_be_enabled()
            expect(page.locator("article.is-streaming")).to_contain_text("deliberately long")
        gate.set()
        for page in (browser_page, other):
            expect(page.get_by_test_id("send-message-button")).to_be_visible()
            expect(page.get_by_test_id("message-input")).to_have_value("Draft during held generation")
        assert len(browser_server.client.requests) == 1
    finally:
        gate.set()
        context.close()


def test_delayed_full_refresh_preserves_acknowledged_draft(browser_page: Page, browser_server: BrowserServer) -> None:
    _expose_event_source(browser_page)
    _open_chat_page(browser_page)
    browser_server.state.chats[0].title = "Updated title"
    browser_page.evaluate("performance.clearResourceTimings()")
    _hold_next_response(browser_page, "/fragments/chat")
    _refresh_chat_from_event(browser_page)
    field = browser_page.get_by_test_id("message-input")
    field.fill("Newer draft")
    fragment = browser_page.locator("#chat-fragment")
    expect(fragment).to_have_attribute("data-draft-revision", "1")
    with browser_page.expect_response("**/fragments/chat/composer?*"):
        browser_page.evaluate("window.releaseResponse()")
        _wait_for_animation_frames(browser_page)
        assert fragment.get_attribute("data-draft-revision") == "1"
        assert field.input_value() == "Newer draft"
    expect(browser_page.get_by_test_id("active-chat-title")).to_have_text("Updated title")
    assert _resource_count(browser_page, "/fragments/chat") == 1


def test_delayed_composer_response_cannot_replace_a_newly_selected_chat(
    browser_page: Page, browser_server: BrowserServer
) -> None:
    _open_chat_page(browser_page)
    _create_chat_in_background(browser_page)
    second = browser_server.state.chats[0]
    _hold_next_response(browser_page, "/fragments/chat/composer")
    browser_page.get_by_test_id("message-input").fill("First-chat draft")
    browser_page.wait_for_function("() => typeof window.releaseResponse === 'function'")
    browser_page.get_by_test_id("open-nav-button").click()
    browser_page.locator(f'a[href="/chats/{second.id}"]').click()
    browser_page.wait_for_function(
        "id => document.getElementById('chat-fragment').dataset.chatId === id",
        arg=second.id,
    )
    browser_page.evaluate("window.releaseResponse()")
    _wait_for_animation_frames(browser_page)
    expect(browser_page.get_by_test_id("message-input")).to_have_value("")
    expect(browser_page).to_have_url(f"{browser_server.base_url}/chats/{second.id}")
