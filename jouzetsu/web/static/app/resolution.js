// @ts-check
import { editorFor, requiredElement } from './dom.js';
import {
    MEGAPIXELS, PIXELS_PER_MP, QUICK_RATIOS, RATIOS, SIZES, area, fit, fitRatio, formatRatio, formatSize, inBounds,
    parsePair, range, ratio, scale, scaleSource, size, snap, supportsRatio, swap,
} from './image-sizes.js';

/** @typedef {import('./image-sizes.js').Size} Size */
/** @typedef {import('./image-sizes.js').Range & {input: HTMLInputElement, label: HTMLLabelElement}} Axis */
/** @typedef {{width: Axis, height: Axis}} Dimensions */
/** @typedef {{size: Size, locked: Size | null, pixels: number, requested?: Size}} Resolution */
/** @typedef {'refresh' | 'workflow' | 'source'} Change */

/** @param {Size} value @param {Size | null} [locked] @param {number} [pixels] @returns {Resolution} */
const resolution = (value, locked = null, pixels = area(value)) => ({ size: value, locked, pixels });

/** @param {HTMLElement} group @param {string} selector @returns {Axis | null} */
const axis = (group, selector) => {
    const matches = group.querySelectorAll(`input${selector}:enabled`);
    if (matches.length !== 1 || !(matches[0] instanceof HTMLInputElement)) return null;
    const input = matches[0];
    const min = Number(input.min);
    const step = Number(input.step);
    // Leave ambiguous, unbounded and automatic (zero) controls in the ordinary settings grid.
    if (min <= 0 || !(step > 0) || !input.max) return null;
    const label = input.closest('label');
    if (!label) throw new Error(`Missing label for ${input.name}`);
    return { input, label, ...range(min, Number(input.max), step) };
};

/** @param {Size} value */
const orientation = ({ width, height }) => width === height ? 'Square' : width > height ? 'Landscape' : 'Portrait';

/** @param {Size} value */
const ratioLabel = value => `${formatRatio(value)} · ${orientation(value)}`;

/** @param {Size} requested @param {Size} actual */
const correction = (requested, actual) => requested.width === actual.width && requested.height === actual.height
    ? '' : `${formatSize(requested)} → ${formatSize(actual)}`;

/** @param {HTMLSelectElement} select @param {string} label */
const groupOptions = (select, label) => {
    const group = document.createElement('optgroup');
    group.label = label;
    select.append(group);
    return group;
};

/** @param {HTMLElement} panel */
const createResolution = panel => {
    const required = requiredElement(panel);
    const shape = required('[data-shape]', HTMLElement);
    const summary = required('[data-resolution-summary]', HTMLElement);
    const notice = required('[data-resolution-notice]', HTMLElement);
    const hint = required('[data-resolution-hint]', HTMLElement);
    const dimensionHint = hint.textContent;
    const aspect = required('[data-aspect-ratio]', HTMLSelectElement);
    const quick = required('[data-quick-ratios]', HTMLElement);
    const presets = required('[data-size-preset]', HTMLSelectElement);
    const custom = required('[data-custom-ratio]', HTMLElement);
    const customInput = required('[data-custom-ratio] input', HTMLInputElement);
    const match = required('[data-match-source]', HTMLElement);
    const lock = required('[data-resolution-action="lock"]', HTMLButtonElement);
    const lockLabel = required('[data-resolution-action="lock"] span', HTMLElement);
    const reverse = required('[data-resolution-action="swap"]', HTMLButtonElement);
    const undo = required('[data-resolution-action="undo"]', HTMLButtonElement);
    const sourceRatio = required('[data-resolution-action="source-ratio"]', HTMLButtonElement);
    const currentRatio = new Option('', '');
    currentRatio.hidden = currentRatio.disabled = true;
    aspect.add(currentRatio);
    const ratioOptions = RATIOS.map(value => {
        const option = new Option(ratioLabel(value), formatRatio(value));
        aspect.add(option);
        return { option, value };
    });
    aspect.add(new Option('Custom ratio…', 'custom'));
    const quickRatios = QUICK_RATIOS.map(value => {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'jouzetsu-button';
        const icon = document.createElement('span');
        const label = document.createTextNode('');
        button.append(icon, label);
        button.addEventListener('click', () => {
            aspect.value = button.value;
            aspect.dispatchEvent(new Event('input', { bubbles: true }));
        });
        quick.append(button);
        return { button, icon, label, value };
    });
    presets.add(new Option('Size presets…', ''));
    const sizes = groupOptions(presets, 'Pixels');
    const sizeOptions = SIZES.map(value => {
        const option = new Option();
        sizes.append(option);
        return { option, value };
    });
    const amounts = groupOptions(presets, 'Keep proportions');
    for (const mp of MEGAPIXELS) amounts.append(new Option(`${mp} MP`, String(mp)));

    /** @type {Dimensions | null} */
    let grid = null;
    /** @type {Axis | null} */
    let megapixels = null;
    /** @type {Size | null} */
    let source = null;
    /** @type {Size | null} */
    let scaleInput = null;
    /** @type {Resolution | null} */
    let current = null;
    /** @type {Resolution | null} */
    let previous = null;
    /** @type {(() => void) | null} */
    let restoreFrame = null;
    /** @type {HTMLInputElement | null} */
    let editing = null;
    /** @type {boolean | null} */
    let portrait = null;
    let workflow = '';

    const changed = (control = panel) => control.dispatchEvent(new Event('input', { bubbles: true }));

    /** @param {Resolution | null} state */
    const remember = state => {
        previous = state;
        restoreFrame = null;
        undo.disabled = state === null;
    };

    /** @param {Dimensions} limits @param {boolean} vertical */
    const fillSizes = (limits, vertical) => {
        portrait = vertical;
        for (const { button, icon, label, value: item } of quickRatios) {
            const value = vertical ? swap(item) : item;
            button.disabled = !supportsRatio(ratio(value), limits);
            button.value = label.data = formatRatio(value);
            icon.style.aspectRatio = String(ratio(value));
        }
        for (const { option, value: item } of sizeOptions) {
            const value = vertical ? swap(item) : item;
            option.disabled = !inBounds(value, limits);
            option.value = formatSize(value);
            option.text = correction(value, fit(value, limits)) || option.value;
        }
    };

    /** @param {Resolution} state */
    const display = state => {
        const { width, height } = state.size;
        const longest = Math.max(width, height);
        shape.hidden = !width || !height;
        if (!shape.hidden) {
            shape.style.width = `${100 * width / longest}%`;
            shape.style.height = `${100 * height / longest}%`;
        }
        if (grid) {
            const target = state.locked ?? state.size;
            const label = formatRatio(target);
            const approximate = ratio(target) !== ratio(state.size);
            const step = grid.width.step === grid.height.step
                ? grid.width.step : `${grid.width.step} × ${grid.height.step}`;
            const mp = (area(state.size) / PIXELS_PER_MP).toFixed(2);
            summary.textContent = `${mp} MP · ${step} px steps${approximate ? ' · ≈\u00a0' + label : ''}`;
            lock.setAttribute('aria-pressed', String(Boolean(state.locked)));
            lockLabel.textContent = state.locked ? 'Locked' : 'Lock';
            lock.title = state.locked ? 'Unlock aspect ratio' : 'Lock current aspect ratio';
            currentRatio.text = ratioLabel(target);
            aspect.value = state.locked && ratioOptions.some(({ option }) => option.value === label) ? label : '';
            if (portrait !== (width < height)) fillSizes(grid, width < height);
            for (const { button } of quickRatios) button.setAttribute('aria-pressed', String(button.value === label));
        } else if (megapixels) {
            const error = shape.hidden ? 'Increase megapixels or change the crop to avoid a zero-size output.' : '';
            megapixels.input.setCustomValidity(error);
            summary.textContent = error || `≈ ${formatSize(state.size)} · Source ratio`;
        }
    };

    /** @param {Resolution} state @param {HTMLInputElement | null} [keep] */
    const render = (state, keep = null) => {
        if (grid) {
            if (keep !== grid.width.input) grid.width.input.valueAsNumber = state.size.width;
            if (keep !== grid.height.input) grid.height.input.valueAsNumber = state.size.height;
        } else if (megapixels && keep !== megapixels.input) {
            megapixels.input.valueAsNumber = state.pixels / PIXELS_PER_MP;
        }
        display(state);
    };

    /** @param {number} amount @param {Size | null} [locked] @returns {Resolution} */
    const scaledSource = (amount, locked = current?.locked ?? null) => {
        if (!megapixels || !scaleInput) throw new Error('Source scaling requires a source and a megapixel control');
        const pixels = snap(amount, megapixels) * PIXELS_PER_MP;
        const step = Number(megapixels.input.dataset.sourceScaleStep);
        return resolution(scaleSource(scaleInput, pixels, step), locked, pixels);
    };

    /** ImageScaleToTotalPixels sees the selected pixels, including their integer rounding. @param {Size | null} crop */
    const followCrop = crop => {
        if (!megapixels || !source || !current) return;
        const next = crop ?? source;
        if (scaleInput && ratio(scaleInput) === ratio(next)) return;
        scaleInput = size(next.width, next.height);
        current = scaledSource(current.pixels / PIXELS_PER_MP);
        if (previous) previous = scaledSource(previous.pixels / PIXELS_PER_MP);
        display(current);
    };

    /** @param {boolean} defaults */
    const read = defaults => {
        /** @param {HTMLInputElement} input */
        const value = input => defaults || !Number.isFinite(input.valueAsNumber)
            ? Number(input.dataset.parameterDefault) : input.valueAsNumber;
        if (grid) return resolution(fit(size(value(grid.width.input), value(grid.height.input)), grid));
        if (megapixels) return scaledSource(value(megapixels.input));
        return null;
    };

    /** @param {Resolution} next @param {string} [message] */
    const apply = (next, message = '') => {
        remember(current);
        current = next;
        notice.textContent = message;
        render(current);
    };

    /** @param {Size} requested @param {Size | null} locked @param {number} [pixels] */
    const exact = (requested, locked, pixels) => {
        if (!grid) return;
        const target = locked && supportsRatio(ratio(locked), grid) ? locked : null;
        const actual = target && !inBounds(requested, grid)
            ? fitRatio(target, requested.height, grid)
            : fit(requested, grid);
        apply(resolution(actual, target, pixels), correction(requested, actual));
    };

    /** @param {Size} target @param {boolean} [preferCommon] */
    const reshape = (target, preferCommon = true) => {
        if (!grid || !current) return;
        const value = scale(target, current.pixels, grid, preferCommon);
        const supported = supportsRatio(ratio(target), grid);
        apply(resolution(value, supported ? target : null, current.pixels),
            supported ? '' : 'Used the closest shape allowed by this workflow.');
    };

    /** @param {number} pixels */
    const changeArea = pixels => {
        if (!current) return;
        if (megapixels) {
            const scaled = scaledSource(pixels / PIXELS_PER_MP);
            apply(scaled, pixels === scaled.pixels ? '' : `Adjusted to ${scaled.pixels / PIXELS_PER_MP} MP`);
        } else if (grid) {
            const value = scale(current.locked ?? current.size, pixels, grid);
            apply(resolution(value, current.locked, pixels));
        }
    };

    /** @param {HTMLInputElement} input */
    const edit = input => {
        if (!current) return;
        if (!editing) remember(current);
        editing = input;
        notice.textContent = '';
        const value = input.valueAsNumber;
        if (!Number.isFinite(value)) current = previous ?? current;
        else if (megapixels) current = scaledSource(value);
        else if (grid) {
            const anchor = input === grid.width.input ? 'width' : 'height';
            // The linked field must follow the pixel count the user actually gets.
            const length = snap(value, grid[anchor]);
            const { locked } = current;
            const actual = locked
                ? fitRatio(locked, length, grid, anchor)
                : { ...current.size, [anchor]: length };
            current = resolution(actual, locked);
        }
        render(current, input);
    };

    /** @param {HTMLInputElement} input */
    const draftValue = input => {
        if (input !== editing || !current) return input.value;
        if (megapixels) return String(current.pixels / PIXELS_PER_MP);
        return String(input === grid?.width.input ? current.size.width : current.size.height);
    };

    const commit = () => {
        if (!editing || !current) return;
        const value = draftValue(editing);
        if (value !== editing.value) {
            notice.textContent = editing.value ? `${editing.value} → ${value}` : `Restored ${value}`;
            editing.value = value;
        }
        if (current === previous) remember(null);
        editing = null;
    };

    const closeCustom = () => {
        if (custom.hidden) return;
        custom.hidden = true;
        customInput.setCustomValidity('');
        customInput.value = '';
        if (current) display(current);
    };

    const applyCustom = () => {
        const target = parsePair(customInput.value, 'ratio');
        if (!target || !grid || !supportsRatio(ratio(target), grid)) {
            const message = target ? 'This ratio is outside the workflow limits.' : 'Enter a ratio like 5:3.';
            customInput.setCustomValidity(message);
            customInput.reportValidity();
            return false;
        }
        closeCustom();
        reshape(target);
        aspect.focus();
        return true;
    };

    const prepareSubmission = () => {
        commit();
        if (custom.hidden) return true;
        if (!applyCustom()) return false;
        changed();
        return true;
    };

    /** @param {Element} control */
    const handleControl = control => {
        if (!current || control === panel) return true;
        if (control === customInput) {
            customInput.setCustomValidity('');
            return false;
        }
        if (control instanceof HTMLInputElement) {
            closeCustom();
            edit(control);
            return true;
        }
        commit();
        if (control === aspect) {
            if (aspect.value === 'custom') {
                custom.hidden = false;
                customInput.focus();
                return false;
            }
            const target = parsePair(aspect.value, 'ratio');
            if (!target) return false;
            closeCustom();
            reshape(target);
        } else if (control === presets) {
            const value = presets.value;
            if (!value) return false;
            presets.value = '';
            closeCustom();
            const requested = parsePair(value, 'size');
            if (requested) exact(requested, requested);
            else changeArea(Number(value) * PIXELS_PER_MP);
        }
        return true;
    };

    /** @param {Element} control @param {ReturnType<typeof import('./viewfinder.js').viewfinder>} finder */
    const input = (control, finder) => {
        if (!handleControl(control)) return false;
        if (finder && grid) {
            // Multiple keystrokes form a single edit. Undo also needs the exact pre-edit frame.
            if (control !== undo) restoreFrame ??= finder.captureFrame();
            if (current === previous && restoreFrame) restoreFrame();
            else if (control !== lock) finder.resize(target());
        }
        return true;
    };

    const reset = (resetCrop = false) => {
        const defaults = read(true);
        if (defaults && resetCrop && megapixels) defaults.locked = source;
        if (defaults) apply(defaults);
        closeCustom();
    };

    const matchSourceRatio = () => {
        if (source && grid) reshape(source, false);
        else if (source && megapixels && current) current.locked = source;
    };

    panel.addEventListener('click', event => {
        const button = event.target instanceof Element ? event.target.closest('button') : null;
        const action = button?.dataset.resolutionAction;
        if (!button || !action || !current) return;
        commit();
        if (action !== 'apply') closeCustom();
        switch (action) {
            case 'lock':
                apply({ ...current, locked: current.locked ? null : current.size });
                break;
            case 'swap':
                exact(swap(current.size), current.locked && swap(current.locked), current.pixels);
                break;
            case 'undo':
                if (!previous) return;
                current = previous;
                notice.textContent = '';
                render(current);
                break;
            case 'reset':
                reset();
                break;
            case 'apply':
                if (!applyCustom()) return;
                break;
            case 'cancel':
                aspect.focus();
                return;
            case 'source-ratio':
                matchSourceRatio();
                break;
            case 'source-size':
                if (source && megapixels) changeArea(area(source));
                else if (source) exact(source, source);
                break;
            default:
                throw new Error(`Unknown resolution action: ${action}`);
        }
        changed(button);
        if (button === undo) remember(null);
    });

    panel.addEventListener('paste', event => {
        if (!grid || (event.target !== grid.width.input && event.target !== grid.height.input)) return;
        const text = event.clipboardData?.getData('text') ?? '';
        const requested = parsePair(text, 'size');
        const target = parsePair(text, 'ratio');
        if (!requested && !target) return;
        event.preventDefault();
        commit();
        closeCustom();
        if (requested) exact(requested, current?.locked ? requested : null);
        else if (target) reshape(target);
        changed();
    });
    panel.addEventListener('focusout', commit);
    panel.addEventListener('keydown', event => {
        if (event.isComposing) return;
        if (event.key === 'Enter') commit();
        if (event.target !== customInput || !['Enter', 'Escape'].includes(event.key)) return;
        event.preventDefault();
        if (event.key === 'Enter') {
            if (applyCustom()) changed();
        } else {
            closeCustom();
            aspect.focus();
        }
    });

    /** @param {HTMLElement | null} group */
    const mount = group => {
        // Move only the original labelled fields and keep them inside their own fieldset.
        const settings = panel.closest('[data-workflow-fields]')?.querySelector('[data-setting-fields]');
        settings?.prepend(...panel.querySelectorAll('.jouzetsu-field'));
        megapixels?.input.setCustomValidity('');
        panel.hidden = true;
        grid = null;
        megapixels = null;
        if (!group) return;
        const width = axis(group, '[data-dimension="width"]');
        const height = axis(group, '[data-dimension="height"]');
        if (width && height) {
            grid = { width, height };
            lock.before(width.label);
            lock.after(height.label);
            for (const { option, value } of ratioOptions) option.disabled = !supportsRatio(ratio(value), grid);
            portrait = null;
        } else if (source && !group.querySelector('[data-dimension]:enabled')) {
            megapixels = axis(group, '[data-source-scale-step]');
            if (!megapixels) return;
            lock.before(megapixels.label);
        } else return;
        group.prepend(panel);
        panel.hidden = false;
        lock.hidden = reverse.hidden = quick.hidden = aspect.hidden = sizes.hidden = sourceRatio.hidden = !grid;
        hint.textContent = grid ? dimensionHint : 'ComfyUI scales the source to fit this pixel count.';
        match.hidden = !source;
        for (const option of amounts.querySelectorAll('option')) {
            const mp = Number(option.value);
            const pixels = mp * PIXELS_PER_MP;
            option.disabled = grid
                ? pixels < grid.width.min * grid.height.min || pixels > grid.width.max * grid.height.max
                : Boolean(megapixels && (mp < megapixels.min || mp > megapixels.max));
        }
    };

    /**
     * @param {HTMLElement | null} group @param {string} key
     * @param {Size | null} image @param {Change} reason
     */
    const activate = (group, key, image, reason, lockedRatio = '') => {
        if (reason === 'refresh' && key === workflow) return;
        commit();
        closeCustom();
        workflow = key;
        source = scaleInput = image;
        const initial = reason === 'refresh';
        const last = initial ? null : current;
        mount(group);
        const selected = read(false);
        remember(null);
        notice.textContent = '';
        if (!selected) return;
        current = selected;
        if (!last) {
            const target = parsePair(lockedRatio, 'ratio');
            current.locked = target && (!grid || supportsRatio(ratio(target), grid)) ? target : null;
            // Returning from a draft without dimension fields restores the shape at this workflow's default area.
            if (!initial && grid && current.locked) current.size = scale(current.locked, current.pixels, grid);
        }
        if (last && grid) {
            // A brief visit to a coarser workflow should not permanently round the original size.
            const requested = reason === 'workflow' ? last.requested ?? last.size : last.size;
            exact(requested, last.locked, last.pixels);
            current.requested = requested;
            remember(null);
        } else {
            if (last && megapixels) current = scaledSource(last.pixels / PIXELS_PER_MP, last.locked);
            render(current);
        }
        if (reason === 'source') matchSourceRatio();
    };

    const lockedRatio = () => current?.locked ? formatRatio(current.locked) : current ? '' : undefined;
    const target = () => {
        if (!current) return null;
        if (grid) return current.locked ?? current.size;
        return megapixels ? current.locked : null;
    };
    return {
        activate, input, reset, matchSourceRatio, followCrop, draftValue, lockedRatio, prepareSubmission, target,
    };
};

export const resolutionEditor = editorFor('[data-resolution]', createResolution);
