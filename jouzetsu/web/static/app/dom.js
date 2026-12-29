// @ts-check

/** @param {string} id */
export const byId = (id) => document.getElementById(id);

/** @param {ParentNode} root */
export const requiredElement = root =>
    /** @template {Element} T @param {string} selector @param {new () => T} type */
    (selector, type) => {
        const element = root.querySelector(selector);
        if (!(element instanceof type)) throw new Error(`Missing element: ${selector}`);
        return element;
    };

/**
 * Initialise once per live element. Replacing a fragment discards its editor state.
 * @template {object} T
 * @param {string} selector
 * @param {(panel: HTMLElement) => T} create
 */
export const editorFor = (selector, create) => {
    /** @type {WeakMap<HTMLElement, T>} */
    const editors = new WeakMap();
    /** @param {ParentNode} root */
    return root => {
        const panel = root.querySelector(selector);
        if (!(panel instanceof HTMLElement)) return null;
        const existing = editors.get(panel);
        if (existing) return existing;
        const editor = create(panel);
        editors.set(panel, editor);
        return editor;
    };
};

const CHAT_PATH = /^\/chats\/([A-Za-z0-9]+)$/;
export const chatIdFromPath = (path = location.pathname) => CHAT_PATH.exec(path)?.[1];

export const rememberChat = () => {
    const preference = document.querySelector('[data-last-chat-cookie]');
    const chatId = byId('chat-fragment')?.dataset.chatId;
    if (!(preference instanceof HTMLElement) || !chatId || chatIdFromPath() !== chatId) return;
    document.cookie = `${preference.dataset.lastChatCookie}=${encodeURIComponent(chatId)}; Path=/; SameSite=Lax; Max-Age=${preference.dataset.lastChatCookieMaxAge}`;
};

/** @param {string} markup @param {string} expectedId */
export const parseFragment = (markup, expectedId) => {
    const template = document.createElement('template');
    template.innerHTML = markup.trim();
    const fragment = template.content.firstElementChild;
    return fragment instanceof HTMLElement && fragment.id === expectedId ? fragment : null;
};

/** @param {Element} current @param {Element} next */
export const syncElementAttributes = (current, next) => {
    const nextAttributeNames = new Set(Array.from(next.attributes, (attribute) => attribute.name));
    for (const attribute of Array.from(current.attributes)) {
        if (attribute.name !== 'style' && !nextAttributeNames.has(attribute.name)) {
            current.removeAttribute(attribute.name);
        }
    }
    for (const attribute of Array.from(next.attributes)) {
        if (attribute.name !== 'style' && current.getAttribute(attribute.name) !== attribute.value) {
            current.setAttribute(attribute.name, attribute.value);
        }
    }
};

/** @param {Node} element */
export const cloneChildren = (element) => Array.from(element.childNodes, (child) => child.cloneNode(true));

/** @param {string | undefined} value @param {string} fallback @param {boolean} includeDate */
export const formatTimestamp = (value, fallback, includeDate) => {
    const timestamp = Number(value);
    if (!Number.isFinite(timestamp)) return fallback;
    const date = new Date(timestamp * 1000);
    if (Number.isNaN(date.getTime())) return fallback;
    /** @param {number} part */
    const pad = (part) => String(part).padStart(2, '0');
    const time = `${pad(date.getHours())}:${pad(date.getMinutes())}`;
    return includeDate
        ? `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${time}:${pad(date.getSeconds())}`
        : `${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${time}`;
};

/** @param {ParentNode} root */
export const localizeMessageUpdatedTimes = (root = document) => {
    root.querySelectorAll('[data-message-updated-at]').forEach((timestamp) => {
        if (timestamp instanceof HTMLElement) {
            timestamp.textContent = formatTimestamp(timestamp.dataset.messageUpdatedAt, '', false);
        }
    });
};

/** @param {Element | null} content */
export const localizeMessageDetailsTimes = (content) => {
    if (!(content instanceof HTMLElement)) return;
    content.querySelectorAll('[data-message-details-timestamp]').forEach((timestamp) => {
        if (timestamp instanceof HTMLElement) {
            timestamp.textContent = formatTimestamp(timestamp.dataset.messageDetailsTimestamp, 'Unknown', true);
        }
    });
};

/** @param {string} path */
export const chatFragmentUrl = (path) => {
    const chatId = chatIdFromPath();
    const params = new URLSearchParams(window.location.search);
    if (chatId) params.set('chat_id', chatId);
    return `${path}?${params}`;
};
