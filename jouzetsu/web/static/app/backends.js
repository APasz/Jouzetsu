/** Backend form hints and on-demand status checks. */

import { byId, formatTimestamp, parseFragment } from './dom.js';
import { formField } from './forms.js';
import { isJsonObject } from './json.js';
import { memoryFormId } from './workflows.js';

const STATUS_REFRESH_MS = 3000;
const BACKEND_CONTROL_SELECTOR = '[data-backend-kind], [data-backend-transport]';

/** @param {HTMLDetailsElement} queue @param {AbortSignal} signal @param {string | null} etag */
const refreshQueue = async (queue, signal, etag) => {
    const current = queue.querySelector('.jouzetsu-backend-queue');
    const url = queue.dataset.queueUrl;
    if (!current || !url) throw new Error('Backend queue is missing its contents or URL.');
    const headers = new Headers({ 'HX-Request': 'true' });
    if (etag) headers.set('If-None-Match', etag);
    try {
        const response = await fetch(url, { headers, cache: 'no-store', signal });
        if (response.status === 304 && etag) return etag;
        const markup = response.ok && await response.text();
        if (signal.aborted) return null;
        const next = markup && parseFragment(markup, current.id);
        if (!next) throw new Error('Queue unavailable.');
        next.querySelectorAll('[data-queue-timestamp]').forEach((time) => {
            if (time instanceof HTMLElement) time.textContent = formatTimestamp(time.dataset.queueTimestamp, 'Unknown', true);
        });
        const list = current.querySelector('[role="list"]');
        const scrollTop = list?.scrollTop;
        const focused = list === document.activeElement;
        current.replaceWith(next);
        const replacement = next.querySelector('[role="list"]');
        if (replacement && scrollTop) replacement.scrollTop = scrollTop;
        if (focused) {
            const focus = replacement ?? queue.querySelector('summary');
            if (focus instanceof HTMLElement) focus.focus({ preventScroll: true });
        }
        return response.headers.get('ETag');
    } catch {
        if (!signal.aborted) current.textContent = 'Queue unavailable. Retrying…';
        return null;
    }
};

/** @param {HTMLFormElement | null} form */
const memoryContext = (form) => {
    if (!form) return null;
    // Unload also depends on the selected model. Free VRAM only depends on the server.
    const context = form.dataset.liveContext || formField(form, 'backend_fingerprint')?.value;
    if (!context) throw new Error('Memory action is missing its backend configuration.');
    return context;
};

/**
 * Keep one outstanding request per visible control across equivalent form replacements.
 * @template {HTMLElement} T
 * @param {(target: T, signal: AbortSignal, etag: string | null) => Promise<string | null | void>} refresh
 * @returns {(target: T | null) => void}
 */
const createStatusPoll = (refresh) => {
    /** @type {T | null} */
    let active = null;
    /** @type {string | null} */
    let context = null;
    /** @type {AbortController | null} */
    let controller = null;
    let timer = 0;
    return (target) => {
        const nextContext = target instanceof HTMLButtonElement ? memoryContext(target.form) : null;
        if (active === target && context === nextContext) return;
        if (active instanceof HTMLButtonElement) active.disabled = true;
        controller?.abort();
        window.clearTimeout(timer);
        active = target;
        context = nextContext;
        if (!target) return;
        controller = new AbortController();
        const { signal } = controller;
        /** @type {string | null} */
        let etag = null;
        const poll = async () => {
            if (!target.isConnected) return;
            etag = await refresh(target, signal, etag) ?? null;
            if (!signal.aborted) timer = window.setTimeout(poll, STATUS_REFRESH_MS);
        };
        void poll();
    };
};

export const watchBackendQueue = () => {
    const main = byId('utility-main');
    if (!main || !byId('backends-settings')) return;
    const poll = createStatusPoll(refreshQueue);
    const synchronize = () => poll(
        document.hidden ? null : main.querySelector('[data-tab-panel]:not([hidden]) [data-queue-url][open]'),
    );
    // Backend tabs can be selected by keyboard, history navigation, or a settings refresh.
    new MutationObserver(synchronize).observe(main, {
        subtree: true, childList: true, attributeFilter: ['hidden', 'open'],
    });
    document.addEventListener('visibilitychange', synchronize);
    synchronize();
};

/** @param {HTMLButtonElement} button @param {AbortSignal} signal */
const refreshMemoryAction = async (button, signal) => {
    const form = button.form;
    if (!form || form.dataset.liveSaving === 'true') {
        button.disabled = true;
        return;
    }
    const url = new URL(`${form.action}/ready`);
    const model = formField(form, 'model_id');
    if (model) url.searchParams.set('model_id', model.value);
    let ready = false;
    try {
        const response = await fetch(url, { cache: 'no-store', signal });
        /** @type {unknown} */
        const status = response.ok ? await response.json() : null;
        ready = isJsonObject(status) && status.ready === true;
    } catch { /* Leave the action disabled until a successful check. */ }
    if (signal.aborted) return;
    const current = button.form;
    button.disabled = !ready || !current || current.dataset.liveSaving === 'true'
        || (current !== form && memoryContext(current) !== memoryContext(form));
};

const pollRelease = createStatusPoll(refreshMemoryAction);
const pollUnload = createStatusPoll(refreshMemoryAction);

export const synchronizeMemoryActions = () => {
    const menu = document.hidden ? null : document.querySelector('[data-composer-menu][open]');
    const release = menu?.querySelector('[data-memory-action="free-memory"]');
    const unload = menu?.querySelector('[data-memory-action="unload"]');
    if (release instanceof HTMLButtonElement) {
        /** @type {HTMLSelectElement | null} */
        const workflow = document.querySelector('[data-image-dialog] select[name="workflow"]');
        const formId = memoryFormId(workflow) || '';
        if (release.getAttribute('form') !== formId) release.setAttribute('form', formId);
    }
    pollRelease(release instanceof HTMLButtonElement && release.form ? release : null);
    pollUnload(unload instanceof HTMLButtonElement && unload.form ? unload : null);
};

/** @param {HTMLSelectElement} control */
const synchronizeBackendControl = (control) => {
    const form = control.closest('form');
    if (!(form instanceof HTMLFormElement)) throw new Error('Backend control has no form.');
    if (control.matches('[data-backend-kind]')) {
        const example = control.selectedOptions[0]?.dataset.baseUrlExample;
        const input = form.querySelector('[data-backend-base-url]');
        const hint = form.querySelector('[data-backend-url-example]');
        if (!example || !(input instanceof HTMLInputElement) || !(hint instanceof HTMLElement)) {
            throw new Error('Backend type is missing its URL example or controls.');
        }
        input.placeholder = example;
        hint.textContent = example;
    } else if (control.matches('[data-backend-transport]')) {
        const help = form.querySelector('[data-backend-responses-help]');
        if (!(help instanceof HTMLElement)) throw new Error('Backend transport has no help text.');
        help.hidden = control.value !== control.dataset.responsesValue;
    }
};

/** @param {ParentNode} root */
export const synchronizeBackendControls = (root = document) => {
    for (const control of root.querySelectorAll(BACKEND_CONTROL_SELECTOR)) {
        if (control instanceof HTMLSelectElement) synchronizeBackendControl(control);
    }
};

/** @param {Element} control */
export const handleBackendControlChange = (control) => {
    if (control instanceof HTMLSelectElement && control.matches(BACKEND_CONTROL_SELECTOR)) synchronizeBackendControl(control);
};
