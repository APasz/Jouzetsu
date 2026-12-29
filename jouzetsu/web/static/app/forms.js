import { chatIdFromPath } from './dom.js';

export const CSRF_FORM_FIELD = '_jouzetsu_csrf';
const CSRF_HEADER_NAME = 'X-Jouzetsu-CSRF';

export const csrfToken = () => document.querySelector('[data-csrf-token]')?.getAttribute('data-csrf-token') || '';

export const csrfHeaders = () => ({ 'HX-Request': 'true', [CSRF_HEADER_NAME]: csrfToken() });

/** @param {Element | null} field */
const isTextControl = field => field instanceof HTMLInputElement || field instanceof HTMLTextAreaElement;

/** @param {Element | null} field */
export const textSelection = field => {
    if (!isTextControl(field)) return null;
    const { selectionStart: start, selectionEnd: end, selectionDirection: direction } = field;
    return start === null || end === null ? null : { start, end, direction: direction ?? 'none' };
};

/** @param {HTMLElement} field @param {ReturnType<typeof textSelection>} selection */
export const focusWithSelection = (field, selection) => {
    if (document.activeElement !== field) field.focus({ preventScroll: true });
    if (!selection || !isTextControl(field) || field.selectionStart === null) return;
    const { start, end, direction } = selection;
    if (field.selectionStart !== start || field.selectionEnd !== end || field.selectionDirection !== direction) {
        field.setSelectionRange(start, end, direction);
    }
};

/** @param {HTMLFormElement} form @param {string} name */
export const formField = (form, name) => {
    const field = form.elements.namedItem(name);
    if (field === null || field instanceof HTMLInputElement || field instanceof HTMLTextAreaElement
        || field instanceof HTMLSelectElement) return field;
    throw new Error(`Expected a single field named ${name}`);
};

/** @param {HTMLFormElement} form @param {string} name @param {string} value */
const setHiddenField = (form, name, value) => {
    const input = formField(form, name);
    if (input) {
        input.value = value;
        return;
    }
    const field = document.createElement('input');
    field.type = 'hidden';
    field.name = name;
    field.value = value;
    form.append(field);
};

/** @param {HTMLFormElement} form */
export const addCsrfToken = (form) => {
    if (form.method.toLowerCase() !== 'post') return;
    const token = csrfToken();
    if (!token) return;
    setHiddenField(form, CSRF_FORM_FIELD, token);
    const chatId = chatIdFromPath();
    if (chatId && !form.elements.namedItem('return_chat_id')) {
        setHiddenField(form, 'return_chat_id', chatId);
    }
};

/** @param {HTMLFormElement} form @param {HTMLElement | null} [submitter] */
export const liveFormBody = (form, submitter = null) => {
    const body = new URLSearchParams();
    new FormData(form).forEach((value, name) => {
        if (typeof value === 'string') body.append(name, value);
    });
    if ((submitter instanceof HTMLButtonElement || submitter instanceof HTMLInputElement) && submitter.name) {
        body.set(submitter.name, submitter.value);
    }
    return body;
};

export const synchronizeLiveFormProgress = () => {
    for (const button of document.querySelectorAll('[data-live-was-disabled], [data-live-original-label]')) {
        if (!(button instanceof HTMLButtonElement)) continue;
        if (button.dataset.liveWasDisabled !== undefined) {
            button.disabled = button.dataset.liveWasDisabled === 'true';
            delete button.dataset.liveWasDisabled;
        }
        if (button.dataset.liveOriginalLabel !== undefined) {
            button.textContent = button.dataset.liveOriginalLabel;
            delete button.dataset.liveOriginalLabel;
        }
    }
    for (const form of document.querySelectorAll('form[data-live-saving="true"][data-live-busy-label]')) {
        const group = form.closest('[data-live-group]') || form;
        for (const button of group.querySelectorAll('button[type="submit"]')) {
            if (!(button instanceof HTMLButtonElement)) continue;
            if (!button.hasAttribute('data-live-was-disabled')) button.dataset.liveWasDisabled = String(button.disabled);
            button.disabled = true;
        }
        const button = form.querySelector('[data-busy-label]');
        if (button instanceof HTMLButtonElement) {
            button.dataset.liveOriginalLabel = button.textContent ?? '';
            button.textContent = form.getAttribute('data-live-busy-label');
        }
    }
};

/** @param {HTMLButtonElement} button @param {HTMLInputElement} input @param {boolean} show */
const setPasswordVisibility = (button, input, show) => {
    input.type = show ? 'text' : 'password';
    const action = show ? 'Hide' : 'Show';
    button.textContent = action;
    button.setAttribute('aria-label', `${action} ${button.dataset.passwordLabel}`);
};

/** @param {HTMLButtonElement} button */
export const togglePasswordVisibility = (button) => {
    const input = document.getElementById(button.dataset.passwordToggle ?? '');
    if (input instanceof HTMLInputElement) setPasswordVisibility(button, input, input.type === 'password');
};

/** @param {Element} current @param {Element} next */
export const preservePasswordVisibility = (current, next) => {
    for (const toggle of current.querySelectorAll('[data-password-toggle]')) {
        const id = toggle.getAttribute('data-password-toggle');
        if (!id) continue;
        const escaped = CSS.escape(id);
        const input = current.querySelector(`#${escaped}`);
        if (!(input instanceof HTMLInputElement) || input.type !== 'text') continue;
        const replacement = next.querySelector(`#${escaped}`);
        const nextToggle = next.querySelector(`[data-password-toggle="${escaped}"]`);
        if (replacement instanceof HTMLInputElement && replacement.type === 'password' && nextToggle instanceof HTMLButtonElement) {
            setPasswordVisibility(nextToggle, replacement, true);
        }
    }
};

/** @param {HTMLFormElement} form */
export const scopeChatForm = (form) => {
    const shell = document.getElementById('chat-fragment');
    if (!shell?.dataset.chatId) return;
    const { chatId, revision, draftRevision } = shell.dataset;
    if (!revision || !draftRevision) throw new Error('Missing chat revisions');
    setHiddenField(form, 'chat_id', chatId);
    setHiddenField(form, 'revision', revision);
    setHiddenField(form, 'draft_revision', draftRevision);
};

export const randomIdentifier = () => {
    if (typeof window.crypto?.randomUUID === 'function') return window.crypto.randomUUID();
    if (typeof window.crypto?.getRandomValues !== 'function') throw new Error('Secure browser randomness is unavailable');
    const bytes = new Uint8Array(16);
    window.crypto.getRandomValues(bytes);
    return Array.from(bytes, (value) => value.toString(16).padStart(2, '0')).join('');
};
