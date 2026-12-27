"""Composition roots for Jouzetsu's top-level web workspaces."""

from __future__ import annotations

from ...state import AppState
from ..html import (
    H1,
    H2,
    H3,
    HTML,
    A,
    Button,
    Div,
    Form,
    Header,
    Main,
    P,
    Section,
)
from ..icon import app_icon_url
from ..navigation import LAST_CHAT_COOKIE_MAX_AGE, LAST_CHAT_COOKIE_NAME, UTILITY_PATHS, UtilityName
from .access import access_settings_tab_from_text, render_access_settings
from .backends import render_backends_settings
from .chat import (
    ChatSettingsView,
    ChatView,
    NavigationView,
    render_chat_fragment,
    render_navigation_panel,
    render_settings_panel,
)
from .context import PageContext
from .controls import csrf_context, render_workspace_brand
from .dialogs import (
    render_message_context_menu,
    render_message_details_dialog,
)
from .feedback import render_notice_area, storage_warning
from .global_settings import (
    global_settings_tab_from_text,
    render_global_settings,
)
from .icons import render_icon
from .images import render_image_viewer


def render_main_page(
    state: AppState,
    chat_view: ChatView,
    chat_settings_view: ChatSettingsView,
    navigation_view: NavigationView,
    context: PageContext,
    *,
    edit_message_id: str = "",
    notice: str = "",
    error: str = "",
) -> HTML:
    """Compose the chat workspace around independently refreshable fragments."""

    return Div(
        csrf_context(context),
        render_notice_area(
            notice=notice,
            error=error,
            warning=storage_warning(state),
        ),
        render_navigation_panel(navigation_view),
        render_settings_panel(chat_settings_view),
        Div(cls="jouzetsu-panel-backdrop", data_panel_backdrop="true"),
        render_chat_fragment(chat_view, edit_message_id=edit_message_id),
        render_message_context_menu(),
        render_message_details_dialog(),
        render_image_viewer(),
        cls="jouzetsu-app",
        data_last_chat_cookie=LAST_CHAT_COOKIE_NAME,
        data_last_chat_cookie_max_age=LAST_CHAT_COOKIE_MAX_AGE,
    )


def render_utility_page(
    state: AppState,
    context: PageContext,
    utility: UtilityName,
    *,
    active_tab: str = "",
    notice: str = "",
    error: str = "",
) -> HTML:
    """Wrap one application utility in a navigable page with a home link."""

    match utility:
        case "backends":
            content = render_backends_settings(state, active_tab=active_tab, notice=notice, error=error)
        case "global":
            content = render_global_settings(
                state, active_tab=global_settings_tab_from_text(active_tab), notice=notice, error=error
            )
        case "access":
            content = render_access_settings(
                state, context, active_tab=access_settings_tab_from_text(active_tab), notice=notice, error=error
            )
    return Div(
        csrf_context(context),
        render_notice_area(notice="", error="", warning=storage_warning(state)),
        Header(
            render_workspace_brand(app_icon_url(state.config.ui.icon_colors)),
            cls="jouzetsu-workspace-topbar",
        ),
        Main(content, id="utility-main", cls="jouzetsu-utility-main"),
        cls="jouzetsu-app jouzetsu-utility-app",
    )


def render_empty_chat_page(
    state: AppState,
    navigation: NavigationView,
    context: PageContext,
    *,
    notice: str = "",
    error: str = "",
) -> HTML:
    """An empty shared library needs an explicit create action, not a GET-time write."""
    return Div(
        csrf_context(context),
        render_notice_area(notice=notice, error=error, warning=storage_warning(state)),
        render_navigation_panel(navigation),
        Div(cls="jouzetsu-panel-backdrop", data_panel_backdrop="true"),
        Div(
            Header(
                Button(
                    render_icon("menu"),
                    type="button",
                    cls="jouzetsu-icon-button",
                    data_panel_open="navigation",
                    data_testid="open-nav-button",
                    aria_label="Open chats",
                ),
                H1("Chats", cls="jouzetsu-title"),
                cls="jouzetsu-topbar",
            ),
            Main(
                Section(
                    P("No chats yet.", cls="jouzetsu-empty-state"),
                    Form(
                        Button(
                            "New chat",
                            type="submit",
                            cls="jouzetsu-button jouzetsu-button-primary",
                            data_testid="start-first-chat",
                        ),
                        action="/chats/new",
                        method="post",
                    ),
                    cls="jouzetsu-messages",
                ),
                cls="jouzetsu-main-content",
            ),
            cls="jouzetsu-chat-shell",
        ),
        cls="jouzetsu-app",
    )


def render_launch_page(
    state: AppState,
    context: PageContext,
    *,
    notice: str = "",
    error: str = "",
) -> HTML:
    """Render the protected workspace launcher served at the application root."""

    return Div(
        csrf_context(context),
        render_notice_area(
            notice=notice,
            error=error,
            warning=storage_warning(state),
        ),
        Header(
            render_workspace_brand(app_icon_url(state.config.ui.icon_colors), home_link=False),
            cls="jouzetsu-workspace-topbar",
        ),
        Main(
            Section(
                H1("Choose a workspace", cls="jouzetsu-launch-title"),
                Div(
                    _launch_card(
                        "Chats",
                        "Conversations with your local models.",
                        "launch-chats-link",
                        href="/chats",
                    ),
                    _launch_card(
                        "Characters",
                        "Reusable profiles for character chats.",
                        "launch-characters-link",
                        href="/characters",
                    ),
                    cls="jouzetsu-launch-card-grid",
                ),
                _launch_utilities(context),
                cls="jouzetsu-launch-content",
            ),
            cls="jouzetsu-launch-main",
        ),
        cls="jouzetsu-app jouzetsu-launch-app",
    )


def _launch_card(
    title: str,
    description: str,
    marker: str,
    *,
    href: str,
    utility: bool = False,
) -> HTML:
    return A(
        (H3 if utility else H2)(title, cls="jouzetsu-launch-card-title"),
        P(description, cls="jouzetsu-launch-card-copy"),
        href=href,
        cls="jouzetsu-launch-card is-utility" if utility else "jouzetsu-launch-card",
        data_testid=marker,
    )


def _launch_utilities(context: PageContext) -> HTML | None:
    cards: list[HTML] = []
    if context.decision.can_use_global_settings:
        cards.extend(
            (
                _launch_card(
                    "Backends",
                    "Connections and models.",
                    "backends-button",
                    href=UTILITY_PATHS["backends"],
                    utility=True,
                ),
                _launch_card(
                    "Global settings",
                    "Appearance and app defaults.",
                    "global-settings-button",
                    href=UTILITY_PATHS["global"],
                    utility=True,
                ),
            )
        )
    if context.decision.can_manage_access:
        cards.append(
            _launch_card(
                "Access & Logs",
                "Browser access and logs.",
                "access-settings-button",
                href=UTILITY_PATHS["access"],
                utility=True,
            )
        )
    if not cards:
        return None
    return Section(
        H2("Utilities", cls="jouzetsu-section-title"),
        Div(*cards, cls="jouzetsu-launch-card-grid jouzetsu-launch-utility-grid"),
        cls="jouzetsu-launch-utilities",
        aria_label="Utilities",
    )
