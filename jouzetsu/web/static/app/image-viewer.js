import { byId } from './dom.js';
import { scopeChatForm } from './forms.js';

const MAX_ZOOM = 8;
const ZOOM_STEP = Math.SQRT2;
const WHEEL_PIXELS_PER_STEP = 100;
const WHEEL_LINES_PER_STEP = 3;
const SWIPE_DISTANCE = 40;
const TAP_TOLERANCE = 6;

/** @param {number} offset @param {number} excess */
const panOffset = (offset, excess) => Math.sign(offset) * Math.min(Math.abs(offset), Math.max(0, excess / 2));

/** @param {PointerEvent} a @param {PointerEvent} b */
const distance = (a, b) => Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY);

/** @param {HTMLElement | null} message */
const galleryLinks = (message) => Array.from(message?.querySelector('.jouzetsu-image-grid')?.querySelectorAll('a') ?? []);

/** @param {number} index @param {number} removed @param {number} remaining */
const afterRemoval = (index, removed, remaining) => index > removed ? index - 1 : index % remaining;

/**
 * @param {HTMLDialogElement} dialog
 * @param {(id: string) => HTMLElement | null} findMessage
 */
export const createImageViewer = (dialog, findMessage) => {
    /** @template {Element} T @param {string} selector @param {new () => T} type */
    const required = (selector, type) => {
        const element = dialog.querySelector(selector);
        if (!(element instanceof type)) throw new Error(`Missing image viewer element: ${selector}`);
        return element;
    };
    const stage = required('.jouzetsu-viewer-stage', HTMLElement);
    const image = required('img', HTMLImageElement);
    const status = required('[aria-live]', HTMLElement);
    const name = required('.jouzetsu-viewer-name', HTMLElement);
    const position = required('[data-viewer-position]', HTMLElement);
    const download = required('a[download]', HTMLAnchorElement);
    const deleteForm = required('form', HTMLFormElement);
    const deleteButton = required('button[type="submit"]', HTMLButtonElement);
    const feedback = required('[data-dialog-feedback]', HTMLElement);
    /** @param {'previous' | 'next' | 'fit' | 'in' | 'out'} action */
    const control = (action) => required(`[data-viewer-action="${action}"]`, HTMLButtonElement);
    const previous = control('previous');
    const next = control('next');
    const fit = control('fit');
    const zoomIn = control('in');
    const zoomOut = control('out');

    /** @type {HTMLAnchorElement[]} */
    let links = [];
    let chatId = '';
    let messageId = '';
    let openerIndex = 0;
    let index = 0;
    /** @type {{chatId: string, messageId: string, index: number, count: number} | null} */
    let submitted = null;
    let bounds = stage.getBoundingClientRect();
    let zoom = 1;
    let x = 0;
    let y = 0;
    /** @type {Map<number, PointerEvent>} */
    const pointers = new Map();
    /** @type {PointerEvent | null} */
    let start = null;
    let dragged = false;

    const transform = () => {
        if (image.hidden) return;
        const { width, height } = bounds;
        const scale = Math.min(width / image.naturalWidth, height / image.naturalHeight) * zoom;
        x = panOffset(x, image.naturalWidth * scale - width);
        y = panOffset(y, image.naturalHeight * scale - height);
        image.style.transform = `translate(${x}px, ${y}px) scale(${zoom})`;
    };

    const renderZoom = () => {
        transform();
        stage.classList.toggle('is-zoomed', zoom > 1);
        const label = zoom === 1 ? 'Fit' : `${Number(zoom.toFixed(2))}×`;
        if (fit.textContent !== label) fit.textContent = label;
        zoomOut.disabled = fit.disabled = zoom === 1;
        zoomIn.disabled = Boolean(image.hidden) || zoom === MAX_ZOOM;
    };

    /** @param {number} value @param {number} [clientX] @param {number} [clientY] */
    const setZoom = (value, clientX, clientY) => {
        if (image.hidden) return;
        const anchorX = clientX === undefined ? 0 : clientX - bounds.left - bounds.width / 2;
        const anchorY = clientY === undefined ? 0 : clientY - bounds.top - bounds.height / 2;
        const updated = Math.max(1, Math.min(MAX_ZOOM, value));
        x = anchorX + (x - anchorX) * updated / zoom;
        y = anchorY + (y - anchorY) * updated / zoom;
        zoom = updated;
        renderZoom();
    };

    const syncMetadata = () => {
        const link = links[index];
        position.textContent = `${index + 1} / ${links.length}`;
        previous.hidden = next.hidden = links.length === 1;
        name.textContent = link.title;
        name.title = link.title;
        image.alt = link.querySelector('img')?.alt ?? link.title;
        download.download = image.alt;
        deleteButton.disabled = !link.closest('[data-can-delete-image]');
    };

    /** @param {number} selected */
    const show = (selected) => {
        index = selected;
        syncMetadata();
        feedback.hidden = true;
        download.hidden = true;
        status.textContent = 'Loading image…';
        status.hidden = false;
        image.hidden = true;
        image.src = links[index].href;
        zoom = 1;
        x = y = 0;
        start = null;
        pointers.clear();
        renderZoom();
    };

    /** @param {-1 | 1} delta */
    const step = (delta) => {
        if (links.length > 1) show((index + delta + links.length) % links.length);
    };

    /** @param {HTMLAnchorElement[]} updated */
    const removedIndex = (updated) => {
        // A live refresh can beat the delete response. Only the submitted index distinguishes identical copies.
        if (deleteForm.dataset.chatMutationSaving && submitted?.chatId === chatId
            && submitted.messageId === messageId && submitted.count === links.length) return submitted.index;
        return links.findIndex((link, i) => !updated[i] || link.dataset.imageId !== updated[i].dataset.imageId
            || link.title !== updated[i].title);
    };

    image.addEventListener('load', () => {
        if (!dialog.open) return;
        status.hidden = true;
        image.hidden = false;
        download.href = `${links[index].href}?download=1`;
        download.hidden = false;
        renderZoom();
    });
    image.addEventListener('error', () => {
        status.textContent = 'Image unavailable';
        download.hidden = true;
    });
    const resize = new ResizeObserver(() => {
        bounds = stage.getBoundingClientRect();
        transform();
    });
    dialog.addEventListener('close', () => {
        if (dialog.open) return;
        document.removeEventListener('keydown', handleKeyDown);
        resize.disconnect();
        // Native focus restoration loses the opener when a live edit replaces its message.
        const active = document.activeElement;
        if ((active === document.body || dialog.contains(active)) && byId('chat-fragment')?.dataset.chatId === chatId) {
            links[openerIndex]?.focus({preventScroll: true});
        }
        links = [];
        pointers.clear();
        start = null;
        image.removeAttribute('src');
        download.removeAttribute('href');
    });

    deleteForm.addEventListener('submit', (event) => {
        const link = links[index];
        const imageId = link?.dataset.imageId;
        if (deleteButton.disabled || !imageId || !link.isConnected || deleteForm.dataset.chatMutationSaving) {
            event.preventDefault();
            event.stopPropagation();
            return;
        }
        // Freeze the selected occurrence while the shared mutation handler flushes drafts.
        scopeChatForm(deleteForm);
        submitted = {chatId, messageId, index, count: links.length};
        deleteForm.action = `/messages/${encodeURIComponent(messageId)}/images/${index}/${imageId}/delete`;
    });
    previous.addEventListener('click', () => step(-1));
    next.addEventListener('click', () => step(1));
    fit.addEventListener('click', () => setZoom(1));
    zoomIn.addEventListener('click', () => setZoom(zoom * ZOOM_STEP));
    zoomOut.addEventListener('click', () => setZoom(zoom / ZOOM_STEP));
    // Reaching a zoom limit disables the focused button and can move focus to the body.
    /** @param {KeyboardEvent} event */
    const handleKeyDown = (event) => {
        if (!dialog.open || event.defaultPrevented || event.ctrlKey || event.metaKey || event.altKey) return;
        switch (event.key) {
            case 'ArrowLeft': step(-1); break;
            case 'ArrowRight': step(1); break;
            case '+': case '=': zoomIn.click(); break;
            case '-': zoomOut.click(); break;
            case '0': fit.click(); break;
            default: return;
        }
        event.preventDefault();
    };

    stage.addEventListener('wheel', (event) => {
        event.preventDefault();
        const unit = event.deltaMode === WheelEvent.DOM_DELTA_PIXEL ? WHEEL_PIXELS_PER_STEP
            : event.deltaMode === WheelEvent.DOM_DELTA_LINE ? WHEEL_LINES_PER_STEP : 1;
        const steps = Math.max(-1, Math.min(1, -event.deltaY / unit));
        setZoom(zoom * ZOOM_STEP ** steps, event.clientX, event.clientY);
    }, {passive: false});

    // A native fling can swallow the first tap on a control after a swipe.
    stage.addEventListener('touchmove', (event) => event.preventDefault(), {passive: false});
    stage.addEventListener('pointerdown', (event) => {
        if (event.button !== 0 || pointers.size >= 2) return;
        stage.setPointerCapture(event.pointerId);
        pointers.set(event.pointerId, event);
        start = pointers.size === 1 ? event : null;
        dragged = false;
    });
    stage.addEventListener('pointermove', (event) => {
        const last = pointers.get(event.pointerId);
        if (!last) return;
        pointers.set(event.pointerId, event);
        const dx = event.clientX - last.clientX;
        const dy = event.clientY - last.clientY;
        if (!dragged && start && distance(start, event) > TAP_TOLERANCE) dragged = true;
        if (pointers.size === 2) {
            for (const other of pointers.values()) {
                if (other === event) continue;
                const ratio = distance(event, other) / Math.max(1, distance(last, other));
                // Translate by the midpoint movement before zooming about its new position.
                x += dx / 2;
                y += dy / 2;
                setZoom(zoom * ratio, (event.clientX + other.clientX) / 2, (event.clientY + other.clientY) / 2);
            }
        } else if (zoom > 1) {
            x += dx;
            y += dy;
            transform();
        }
    });
    stage.addEventListener('pointerup', (event) => {
        if (!pointers.delete(event.pointerId) || !start) return;
        const dx = event.clientX - start.clientX;
        const dy = event.clientY - start.clientY;
        start = null;
        if (!dragged && Math.hypot(dx, dy) <= TAP_TOLERANCE) {
            setZoom(zoom > 1 ? 1 : 2, event.clientX, event.clientY);
        } else if (zoom === 1 && Math.abs(dx) >= SWIPE_DISTANCE && Math.abs(dx) > Math.abs(dy)) {
            step(dx < 0 ? 1 : -1);
        }
    });
    stage.addEventListener('lostpointercapture', (event) => {
        if (pointers.delete(event.pointerId)) start = null;
    });

    return {
        /** @param {HTMLAnchorElement} link */
        open(link) {
            const message = link.closest('article');
            chatId = byId('chat-fragment')?.dataset.chatId ?? '';
            messageId = message?.dataset.messageId ?? '';
            links = galleryLinks(message);
            openerIndex = links.indexOf(link);
            if (!chatId || !messageId || openerIndex < 0) throw new Error('Image has no message gallery');
            dialog.showModal();
            document.addEventListener('keydown', handleKeyDown);
            resize.observe(stage);
            show(openerIndex);
        },
        synchronize() {
            if (!dialog.open) return;
            if (byId('chat-fragment')?.dataset.chatId !== chatId) return dialog.close();
            const current = links[index];
            if (current.isConnected && !current.closest('.is-removing')) return;
            const updated = galleryLinks(findMessage(messageId));
            if (!updated.length) return dialog.close();

            // Never switch to a regenerated or reordered batch under the reader.
            const removed = updated.length === links.length - 1 ? removedIndex(updated) : null;
            if (removed === null && updated.length !== links.length) return dialog.close();
            for (const [i, link] of updated.entries()) {
                const prior = removed !== null && i >= removed ? i + 1 : i;
                if (link.dataset.imageId !== links[prior].dataset.imageId) return dialog.close();
            }

            links = updated;
            if (removed !== null) {
                openerIndex = afterRemoval(openerIndex, removed, links.length);
                const selected = afterRemoval(index, removed, links.length);
                if (index === removed) return show(selected);
                index = selected;
            }
            syncMetadata();
        },
    };
};
