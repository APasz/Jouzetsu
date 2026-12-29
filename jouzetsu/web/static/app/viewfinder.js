// @ts-check
import { editorFor, requiredElement } from './dom.js';
import { formatSize, isDimension, ratio, size } from './image-sizes.js';
import { isJsonObject, isNonNegativeInteger } from './json.js';

/** @typedef {import('./image-sizes.js').Size} Size */
/** @typedef {Size & {id: string}} Source */
/** @typedef {Size & {left: number, top: number}} Crop */
/** @typedef {{id: number, x: number, y: number, scaleX: number, scaleY: number}} Drag */

/** @param {HTMLSelectElement | null} select @returns {Source | null} */
export const selectedSource = select => {
    if (!select?.value || select.matches(':disabled')) return null;
    const option = select.selectedOptions[0];
    if (!option) throw new Error('Missing source image');
    const width = Number(option.dataset.width);
    const height = Number(option.dataset.height);
    if (!isDimension(width) || !isDimension(height)) throw new Error('Invalid source dimensions');
    return { id: select.value, width, height };
};

/** @param {string} text @param {Size} source @returns {Crop} */
const readCrop = (text, source) => {
    /** @type {unknown} */
    const value = JSON.parse(text);
    if (!isJsonObject(value)) throw new Error('Invalid source crop');
    const { left, top, width, height } = value;
    if (!isNonNegativeInteger(left) || !isNonNegativeInteger(top)
        || !isDimension(width) || !isDimension(height)
        || left + width > source.width || top + height > source.height) {
        throw new Error('Invalid source crop coordinates');
    }
    return { left, top, width, height };
};

/** @param {Size} source @param {number} aspect @param {number} zoom */
const frameSize = (source, aspect, zoom) => {
    const height = Math.min(source.width / aspect, source.height) / zoom;
    return size(Math.max(1, Math.round(height * aspect)), Math.max(1, Math.round(height)));
};

/** @param {number} value @param {number} max */
const offset = (value, max) => Math.min(max, Math.max(0, Math.round(value)));

/** @param {HTMLElement} root */
const createViewfinder = root => {
    const required = requiredElement(root);
    const stage = required('[data-crop-stage]', HTMLElement);
    const preview = required('img', HTMLImageElement);
    const move = required('[data-crop-move]', HTMLButtonElement);
    const frame = required('[data-crop-frame]', HTMLElement);
    const caption = required('[data-crop-size]', HTMLElement);
    const help = required('#crop-help', HTMLElement);
    const grid = required('[data-crop-grid]', HTMLButtonElement);
    const zoom = required('[data-crop-zoom]', HTMLInputElement);
    const zoomLabel = required('[data-zoom-label]', HTMLElement);
    const reset = required('[data-crop-reset]', HTMLButtonElement);
    const field = required('[name="source_crop"]', HTMLInputElement);

    /** @type {Source | null} */
    let source = null;
    /** @type {Drag | null} */
    let drag = null;
    /** @type {Crop} */
    const crop = { left: 0, top: 0, width: 0, height: 0 };
    let aspect = 1;
    let focusX = 0;
    let focusY = 0;

    // Recomputing the centre from every rounded zoom step would drift half a pixel on odd sizes.
    const rememberFocus = () => {
        focusX = crop.left + crop.width / 2;
        focusY = crop.top + crop.height / 2;
    };

    // Keep coordinates in oriented original pixels. A drag only updates the position and form value.
    /** @param {number} x @param {number} y @param {boolean} [force] */
    const position = (x, y, force = false) => {
        if (!source) return false;
        const left = offset(x, source.width - crop.width);
        const top = offset(y, source.height - crop.height);
        if (!force && crop.left === left && crop.top === top) return false;
        crop.left = left;
        crop.top = top;
        frame.style.left = `${100 * left / source.width}%`;
        frame.style.top = `${100 * top / source.height}%`;
        field.value = field.disabled ? '' : JSON.stringify(crop);
        return true;
    };

    /** @param {Size} extent @param {number} x @param {number} y */
    const place = ({ width, height }, x, y) => {
        if (!source) return;
        crop.width = width;
        crop.height = height;
        frame.style.width = `${100 * width / source.width}%`;
        frame.style.height = `${100 * height / source.height}%`;
        const full = width === source.width && height === source.height;
        move.disabled = field.disabled = full;
        position(x, y, true);
        caption.textContent = `${full ? 'Full image' : 'Crop'} · ${formatSize(crop)}`;
        help.textContent = full ? 'Zoom to crop' : 'Drag or use arrow keys';
        zoomLabel.textContent = `${zoom.value}×`;
        zoom.setAttribute('aria-valuetext', zoomLabel.textContent);
        reset.disabled = full && zoom.valueAsNumber === 1;
    };

    /** @param {boolean} [centre] */
    const fit = (centre = false) => {
        if (!source) return;
        const extent = frameSize(source, aspect, zoom.valueAsNumber);
        if (centre) {
            focusX = source.width / 2;
            focusY = source.height / 2;
        }
        place(extent, focusX - extent.width / 2, focusY - extent.height / 2);
    };

    /** @param {Size | null} target @param {boolean} [centre] */
    const resize = (target, centre = false) => {
        if (!source || root.hidden || (!target && !centre)) return;
        const next = ratio(target ?? source);
        if (next === aspect && !centre) return;
        aspect = next;
        if (centre) zoom.value = zoom.min;
        fit(centre);
    };

    const captureFrame = () => {
        if (!source || root.hidden) return null;
        const prior = { ...crop, aspect, zoom: zoom.value, focusX, focusY };
        return () => {
            aspect = prior.aspect;
            // Preserve a deliberate pan or zoom made since the size change.
            if (zoom.value !== prior.zoom || focusX !== prior.focusX || focusY !== prior.focusY) fit();
            else place(prior, prior.left, prior.top);
        };
    };

    const restore = () => {
        if (!source) return;
        zoom.value = zoom.min;
        aspect = ratio(source);
        fit(true);
    };

    /** @param {Source | null} image @param {Size | null} target @param {import('./resolution.js').Change} reason */
    const activate = (image, target, reason) => {
        root.hidden = !image;
        if (!image) {
            preview.removeAttribute('src');
            if (reason === 'source') {
                source = null;
                field.value = '';
            }
            field.disabled = true;
            return;
        }
        const url = `/images/${image.id}?thumbnail=1`;
        if (preview.getAttribute('src') !== url) preview.src = url;
        if (source?.id === image.id && reason !== 'source') {
            field.disabled = !field.value;
            if (reason === 'workflow') resize(target);
            return;
        }
        const saved = !source && reason !== 'source' && field.value ? readCrop(field.value, image) : null;
        source = image;
        stage.style.setProperty('--source-aspect', String(ratio(image)));
        // A full-image draft can have a different output shape. The first shape pick must still crop it.
        aspect = ratio(saved ? target ?? saved : image);
        zoom.valueAsNumber = saved ? Math.min(image.width / saved.width, image.height / saved.height) : 1;
        // Preserve the exact saved selection, even with a rounded output size or a legacy full-image draft.
        if (saved) place(saved, saved.left, saved.top);
        else place(image, 0, 0);
        rememberFocus();
    };

    zoom.addEventListener('input', () => fit());
    reset.addEventListener('click', () => reset.dispatchEvent(new Event('input', { bubbles: true })));
    grid.addEventListener('click', () => {
        grid.setAttribute('aria-pressed', String(frame.toggleAttribute('data-thirds')));
    });

    /** @param {number} left @param {number} top */
    const pan = (left, top) => {
        if (!position(left, top)) return;
        rememberFocus();
        field.dispatchEvent(new Event('input', { bubbles: true }));
    };

    move.addEventListener('pointerdown', event => {
        if (!source || !event.isPrimary || event.button !== 0 || move.disabled) return;
        const rect = stage.getBoundingClientRect();
        const scaleX = source.width / rect.width;
        const scaleY = source.height / rect.height;
        const x = (event.clientX - rect.left) * scaleX;
        const y = (event.clientY - rect.top) * scaleY;
        if (x < crop.left || x > crop.left + crop.width || y < crop.top || y > crop.top + crop.height) {
            pan(x - crop.width / 2, y - crop.height / 2);
        }
        drag = { id: event.pointerId, x: event.clientX * scaleX - crop.left,
            y: event.clientY * scaleY - crop.top, scaleX, scaleY };
        move.setPointerCapture(event.pointerId);
    });
    move.addEventListener('pointermove', event => {
        if (drag?.id === event.pointerId) pan(event.clientX * drag.scaleX - drag.x, event.clientY * drag.scaleY - drag.y);
    });
    move.addEventListener('lostpointercapture', () => { drag = null; });
    move.addEventListener('keydown', event => {
        const step = event.shiftKey ? 10 : 1;
        switch (event.key) {
            case 'ArrowLeft': pan(crop.left - step, crop.top); break;
            case 'ArrowRight': pan(crop.left + step, crop.top); break;
            case 'ArrowUp': pan(crop.left, crop.top - step); break;
            case 'ArrowDown': pan(crop.left, crop.top + step); break;
            default: return;
        }
        event.preventDefault();
    });
    move.addEventListener('click', event => {
        if (!event.detail && source) pan((source.width - crop.width) / 2, (source.height - crop.height) / 2);
    });
    const active = () => !root.hidden;
    const selection = () => active() && !field.disabled ? crop : null;
    return { activate, resize, captureFrame, restore, selection, active };
};

export const viewfinder = editorFor('[data-viewfinder]', createViewfinder);
