/** Backend form hints and on-demand status checks. */

import { byId, formatTimestamp, parseFragment } from './dom.js';
import { memoryFormId } from './workflows.js';

const STATUS_REFRESH_MS = 3000;

const refreshQueue = async (queue, signal, etag) => {
    const current = queue.querySelector('.jouzetsu-backend-queue');
    const headers = new Headers({ 'HX-Request': 'true' });
    if (etag) headers.set('If-None-Match', etag);
    try {
        const response = await fetch(queue.dataset.queueUrl, { headers, cache: 'no-store', signal });
        if (response.status === 304 && etag) return etag;
        const markup = response.ok && await response.text();
        if (signal.aborted) return null;
        const next = markup && parseFragment(markup, current.id);
        if (!next) throw new Error('Queue unavailable.');
        next.querySelectorAll('[data-queue-timestamp]').forEach((time) => {
            time.textContent = formatTimestamp(time.dataset.queueTimestamp, 'Unknown', true);
        });
        const list = current.querySelector('[role="list"]');
        const scrollTop = list?.scrollTop;
        const focused = list === document.activeElement;
        current.replaceWith(next);
        const replacement = next.querySelector('[role="list"]');
        if (replacement && scrollTop) replacement.scrollTop = scrollTop;
        if (focused) (replacement || queue.querySelector('summary')).focus({ preventScroll: true });
        return response.headers.get('ETag');
    } catch {
        if (!signal.aborted) current.textContent = 'Queue unavailable. Retrying…';
        return null;
    }
};

/** Keep one outstanding request per visible control, including when its linked form changes. */
const createStatusPoll = (refresh) => {
    let active = null;
    let form = null;
    let controller = null;
    let timer = 0;
    return (target) => {
        const nextForm = target instanceof HTMLButtonElement ? target.form : null;
        if (active === target && form === nextForm) return;
        if (active instanceof HTMLButtonElement) active.disabled = true;
        controller?.abort();
        window.clearTimeout(timer);
        active = target;
        form = nextForm;
        if (!target) return;
        controller = new AbortController();
        const { signal } = controller;
        let previous = null;
        const poll = async () => {
            if (!target.isConnected) return;
            previous = await refresh(target, signal, previous);
            if (!signal.aborted) timer = window.setTimeout(poll, STATUS_REFRESH_MS);
        };
        void poll();
    };
};

export const watchBackendQueue = () => {
    if (!byId('backends-settings')) return;
    const main = byId('utility-main');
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

const refreshMemoryAction = async (button, signal) => {
    const form = button.form;
    if (!form || form.dataset.liveSaving === 'true') {
        button.disabled = true;
        return;
    }
    const url = new URL(`${form.action}/ready`);
    const model = form.elements.namedItem('model_id');
    if (model) url.searchParams.set('model_id', model.value);
    let ready = false;
    try {
        const response = await fetch(url, { cache: 'no-store', signal });
        ready = response.ok && (await response.json()).ready === true;
    } catch { /* Leave the action disabled until a successful check. */ }
    if (!signal.aborted && button.form === form) button.disabled = !ready || form.dataset.liveSaving === 'true';
};

const pollRelease = createStatusPoll(refreshMemoryAction);
const pollUnload = createStatusPoll(refreshMemoryAction);

export const synchronizeMemoryActions = () => {
    const menu = document.hidden ? null : document.querySelector('[data-composer-menu][open]');
    const release = menu?.querySelector('[data-memory-action="free-memory"]');
    const unload = menu?.querySelector('[data-memory-action="unload"]');
    if (release) {
        const workflow = document.querySelector('[data-image-dialog] select[name="workflow"]');
        release.setAttribute('form', memoryFormId(workflow) || '');
    }
    pollRelease(release?.form ? release : null);
    pollUnload(unload?.form ? unload : null);
};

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

export const synchronizeBackendControls = (root = document) => {
    root.querySelectorAll('[data-backend-kind], [data-backend-transport]').forEach(synchronizeBackendControl);
};

export const handleBackendControlChange = (control) => {
    if (control instanceof HTMLSelectElement && control.matches('[data-backend-kind], [data-backend-transport]')) {
        synchronizeBackendControl(control);
    }
};
