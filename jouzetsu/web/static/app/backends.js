/** Backend-specific form hints and live queue inspection. */

import { byId, formatTimestamp, parseFragment } from './dom.js';

const QUEUE_REFRESH_MS = 3000;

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

export const watchBackendQueue = () => {
    if (!byId('backends-settings')) return;
    const main = byId('utility-main');
    let active = null;
    let controller = null;
    let timer = 0;
    const synchronize = () => {
        const queue = document.hidden ? null : main.querySelector('[data-tab-panel]:not([hidden]) [data-queue-url][open]');
        if (active === queue) return;
        active = queue;
        controller?.abort();
        window.clearTimeout(timer);
        if (!queue) return;
        controller = new AbortController();
        const { signal } = controller;
        let etag = null;
        const poll = async () => {
            etag = await refreshQueue(queue, signal, etag);
            if (!signal.aborted) timer = window.setTimeout(poll, QUEUE_REFRESH_MS);
        };
        void poll();
    };
    // Backend tabs can be selected by keyboard, history navigation, or a settings refresh.
    new MutationObserver(synchronize).observe(main, {
        subtree: true, childList: true, attributeFilter: ['hidden', 'open'],
    });
    document.addEventListener('visibilitychange', synchronize);
    synchronize();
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
