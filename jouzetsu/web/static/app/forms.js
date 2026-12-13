const CSRF_FORM_FIELD = '_jouzetsu_csrf';
const CSRF_HEADER_NAME = 'X-Jouzetsu-CSRF';

export const csrfToken = () => document.querySelector('[data-csrf-token]')?.getAttribute('data-csrf-token') || '';

export const csrfHeaders = () => ({ 'HX-Request': 'true', [CSRF_HEADER_NAME]: csrfToken() });

export const addCsrfToken = (form) => {
    if (!(form instanceof HTMLFormElement) || form.method.toLowerCase() !== 'post') return;
    const token = csrfToken();
    if (!token) return;
    let input = form.querySelector(`input[name="${CSRF_FORM_FIELD}"]`);
    if (!(input instanceof HTMLInputElement)) {
        input = document.createElement('input');
        input.type = 'hidden';
        input.name = CSRF_FORM_FIELD;
        form.append(input);
    }
    input.value = token;
    const match = window.location.pathname.match(/^\/chats\/([A-Za-z0-9]+)$/);
    if (match && !form.elements.namedItem('return_chat_id')) {
        const destination = document.createElement('input'); destination.type = 'hidden'; destination.name = 'return_chat_id'; destination.value = match[1]; form.append(destination);
    }
};

export const liveFormBody = (form, submitter = null) => {
    const body = new URLSearchParams();
    new FormData(form).forEach((value, name) => {
        if (typeof value === 'string') body.append(name, value);
    });
    if (submitter?.name) body.set(submitter.name, submitter.value);
    return body;
};

export const synchronizeLiveFormProgress = () => {
    document.querySelectorAll('[data-live-was-disabled]').forEach((button) => {
        button.disabled = button.dataset.liveWasDisabled === 'true';
        delete button.dataset.liveWasDisabled;
    });
    document.querySelectorAll('[data-live-original-label]').forEach((button) => {
        button.textContent = button.dataset.liveOriginalLabel;
        delete button.dataset.liveOriginalLabel;
    });
    for (const form of document.querySelectorAll('form[data-live-saving="true"][data-live-busy-label]')) {
        const group = form.closest('[data-live-group]') || form;
        group.querySelectorAll('button[type="submit"]').forEach((button) => {
            if (!button.hasAttribute('data-live-was-disabled')) button.dataset.liveWasDisabled = String(button.disabled);
            button.disabled = true;
        });
        const button = form.querySelector('[data-busy-label]');
        if (button) {
            button.dataset.liveOriginalLabel = button.textContent;
            button.textContent = form.dataset.liveBusyLabel;
        }
    }
};

const setPasswordVisibility = (button, input, show) => {
    input.type = show ? 'text' : 'password';
    const action = show ? 'Hide' : 'Show';
    button.textContent = action;
    button.setAttribute('aria-label', `${action} ${button.dataset.passwordLabel}`);
};

export const togglePasswordVisibility = (button) => {
    const input = document.getElementById(button.dataset.passwordToggle);
    if (input instanceof HTMLInputElement) setPasswordVisibility(button, input, input.type === 'password');
};

export const preservePasswordVisibility = (current, next) => {
    for (const toggle of current.querySelectorAll('[data-password-toggle]')) {
        const input = current.querySelector(`#${CSS.escape(toggle.dataset.passwordToggle)}`);
        const replacement = next.querySelector(`#${CSS.escape(toggle.dataset.passwordToggle)}`);
        const nextToggle = next.querySelector(`[data-password-toggle="${CSS.escape(toggle.dataset.passwordToggle)}"]`);
        if (input?.type === 'text' && replacement?.type === 'password' && nextToggle) {
            setPasswordVisibility(nextToggle, replacement, true);
        }
    }
};

export { CSRF_FORM_FIELD };


export const scopeChatForm = (form) => {
    const shell = document.getElementById('chat-fragment');
    if (!(form instanceof HTMLFormElement) || !shell?.dataset.chatId) return;
    for (const [name, value] of Object.entries({chat_id: shell.dataset.chatId, revision: shell.dataset.revision, draft_revision: shell.dataset.draftRevision})) {
        let input = form.elements.namedItem(name);
        if (!(input instanceof HTMLInputElement)) {
            input = document.createElement('input'); input.type = 'hidden'; input.name = name; form.append(input);
        }
        input.value = value;
    }
};


export const randomIdentifier = () => {
    if (typeof window.crypto?.randomUUID === 'function') return window.crypto.randomUUID();
    if (typeof window.crypto?.getRandomValues !== 'function') throw new Error('Secure browser randomness is unavailable');
    const bytes = new Uint8Array(16);
    window.crypto.getRandomValues(bytes);
    return Array.from(bytes, (value) => value.toString(16).padStart(2, '0')).join('');
};
