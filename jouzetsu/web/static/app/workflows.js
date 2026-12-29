// @ts-check
import { requiredElement } from './dom.js';
import { DraftController } from './drafts.js';
import { isDimension, range } from './image-sizes.js';
import { saveImages } from './images.js';
import { RETRY_IMAGE_DRAFT_NOTICE_ACTION } from './notices.js';
import { resolutionEditor } from './resolution.js';
import { selectedSource, viewfinder } from './viewfinder.js';

/** @typedef {HTMLInputElement | HTMLTextAreaElement | HTMLSelectElement} Field */
/** @typedef {import('./notices.js').NoticeController} Notices */

/** @returns {HTMLDialogElement | null} */
const imageDialog = () => document.querySelector('[data-image-dialog]');
/** @param {HTMLDialogElement | null} dialog */
export const imageForm = dialog => dialog && requiredElement(dialog)('form[data-chat-mutation]', HTMLFormElement);

/** @param {HTMLSelectElement} select */
export const imageWorkflow = select => select.value || select.dataset.unavailableWorkflow || '';

/** @param {HTMLSelectElement} select @param {string} key */
export const restoreImageWorkflow = (select, key) => {
    const option = Array.from(select.options).find(({ value, dataset }) =>
        value === key || dataset.textWorkflow === key || dataset.imageWorkflow === key);
    if (option) {
        option.value = key;
        option.selected = true;
        delete select.dataset.unavailableWorkflow;
    } else {
        select.dataset.unavailableWorkflow = key;
        select.value = '';
    }
};

/** @param {ParentNode} root */
export const prepareWorkflowControls = root => {
    // Without a minimum, the browser anchors step validation to the value attribute.
    for (const input of root.querySelectorAll('input[data-parameter-default]:not([min], [step="any"])')) {
        if (!(input instanceof HTMLInputElement) || input.defaultValue === input.dataset.parameterDefault) continue;
        const edit = input.value;
        input.defaultValue = input.dataset.parameterDefault ?? '';
        input.value = edit;
    }
};

/** @param {HTMLSelectElement | null} select */
export const memoryFormId = select => select?.selectedOptions[0]?.dataset.memoryForm;

/** @param {ParentNode} root @param {string} selector @returns {NodeListOf<Field>} */
const fieldsIn = (root, selector) => root.querySelectorAll(selector);

/** @param {Field} field @param {boolean} editing */
const parameterName = (field, editing) =>
    (editing ? field.dataset.imageName : field.dataset.textName) ?? field.name;

/** @param {HTMLFieldSetElement} group @param {boolean} editing */
const activateVariant = (group, editing) => {
    for (const field of fieldsIn(group, '[data-text-name]')) {
        const name = parameterName(field, editing);
        const disabled = !name;
        if (field.disabled !== disabled) field.disabled = disabled;
        if (name && field.name !== name) field.name = name;
    }
};

/** @param {Element} group */
const updateBatch = group => {
    const required = requiredElement(group);
    const input = required('input', HTMLInputElement);
    const { min, max } = range(Number(input.min), Number(input.max), Number(input.step));
    // Native steppers align an off-grid entry in the requested direction before advancing further.
    const value = input.valueAsNumber || 0;
    required('[data-batch-step="minus"]', HTMLButtonElement).disabled = value <= min;
    required('[data-batch-step="plus"]', HTMLButtonElement).disabled = value >= max;
};

/** @param {Field} field */
const settingLabel = field => {
    const label = field.closest('label')?.querySelector('.jouzetsu-field-label');
    const placeholder = field instanceof HTMLSelectElement ? '' : field.placeholder;
    return `${label?.textContent} ${field.value || placeholder || '—'}`;
};

/** @param {HTMLDetailsElement} details @param {NodeListOf<Field>} [fields] */
export const updateSettingSummary = (details, fields = fieldsIn(details, '[data-parameter-default]:enabled')) => {
    if (details.open) return;
    const [first, second] = fields;
    if (!first) return;
    const text = first instanceof HTMLTextAreaElement
        ? first.value.trim() || 'Optional'
        : settingLabel(first) + (second ? ` · ${settingLabel(second)}` : '');
    const summary = requiredElement(details)('[data-setting-summary]', HTMLElement);
    if (summary.textContent !== text) summary.textContent = text;
};

/** @param {HTMLElement} controls @param {boolean} hasImage */
const showSettings = (controls, hasImage) => {
    for (const group of controls.querySelectorAll('[data-workflow-fields]:enabled')) {
        for (const details of group.querySelectorAll('details')) {
            const fields = fieldsIn(details, '[data-parameter-default]:enabled');
            details.hidden = !fields.length;
            if (details.hidden) continue;
            const previous = details.dataset.defaultOpen;
            // Respect a manual toggle while the paired workflow changes under it.
            if (details.hasAttribute('data-sampling') && (previous === undefined || previous === String(details.open))) {
                details.open = hasImage || fields.length <= 3 || Boolean(details.querySelector(':invalid'));
                details.dataset.defaultOpen = String(details.open);
            }
            updateSettingSummary(details, fields);
        }
        for (const batch of group.querySelectorAll('.jouzetsu-batch-size:has(input:enabled)')) updateBatch(batch);
    }
};

/**
 * @param {HTMLDialogElement} dialog
 * @param {ReturnType<typeof resolutionEditor>} resolution
 * @param {ReturnType<typeof viewfinder>} finder
 */
const syncImageInput = (dialog, resolution, finder) => {
    const crop = finder?.selection() ?? null;
    resolution?.followCrop(crop);
    const content = crop ? 'Selected crop' : finder?.active() ? 'Full image' : 'Prompt and settings';
    const destination = requiredElement(dialog)('[data-image-destination]', HTMLElement);
    const text = `${content} → ComfyUI`;
    if (destination.textContent !== text) destination.textContent = text;
};

/** @param {HTMLDialogElement} dialog @param {import('./resolution.js').Change} [reason] */
export const showWorkflowControls = (dialog, reason = 'refresh') => {
    const required = requiredElement(dialog);
    const select = required('select[name="workflow"]', HTMLSelectElement);
    const option = select.selectedOptions[0];
    const formId = memoryFormId(select);
    for (const action of dialog.querySelectorAll('[data-memory-actions] > [data-memory-form]')) {
        if (action instanceof HTMLElement) action.hidden = action.dataset.memoryForm !== formId;
    }
    const controls = required('[data-workflow-controls]', HTMLElement);
    /** @type {HTMLFieldSetElement | null} */
    const picker = controls.querySelector('[data-source-picker]');
    const primary = option?.dataset.textWorkflow;
    const selected = primary ?? imageWorkflow(select);
    const source = picker && requiredElement(picker)('select', HTMLSelectElement);
    const editing = Boolean(primary && source?.value);
    const workflow = editing ? option?.dataset.imageWorkflow ?? selected : selected;
    if (primary && option.value !== workflow) option.value = workflow;
    /** @type {HTMLFieldSetElement | null} */
    let active = null;
    for (const group of controls.querySelectorAll('fieldset')) {
        if (!group.hasAttribute('data-workflow-fields')) continue;
        const inactive = group.dataset.workflowFields !== selected;
        if (group.disabled !== inactive) group.disabled = group.hidden = inactive;
        if (!inactive) {
            activateVariant(group, editing);
            if (group.classList.contains('jouzetsu-studio-settings')) active = group;
        }
    }
    if (picker && source) {
        const find = requiredElement(picker);
        picker.disabled = picker.hidden = !primary && !controls.querySelector('[data-requires-source]:enabled');
        source.required = !primary;
        const placeholder = source.options[0];
        if (!placeholder) throw new Error('Missing source picker placeholder');
        if (primary) placeholder.label = source.dataset.noSourceLabel ?? '';
        else placeholder.removeAttribute('label');
        find('[data-source-hint]', HTMLElement).hidden = Boolean(source.value);
        find('[data-remove-source]', HTMLButtonElement).hidden = !source.value;
    }
    const image = selectedSource(source);
    const resolution = resolutionEditor(controls);
    const finder = viewfinder(controls);
    resolution?.activate(active, workflow, image, reason, controls.dataset.lockedRatio);
    finder?.activate(image, resolution?.target() ?? null, reason);
    required('[data-image-mode]', HTMLElement).textContent = image || source?.matches(':enabled:required')
        ? 'Image to image' : 'Text to image';
    syncImageInput(dialog, resolution, finder);
    showSettings(controls, Boolean(image));
    controls.hidden = !controls.querySelector('[data-parameter-default]:enabled, [data-source-picker]:enabled');
};

/** @param {HTMLDialogElement} dialog @param {Element} control */
export const handleWorkflowInput = (dialog, control) => {
    if (control.matches('[data-source-file]')) return false;
    if (control.closest('[data-resolution]')) {
        const resolution = resolutionEditor(dialog);
        const finder = viewfinder(dialog);
        if (!resolution?.input(control, finder)) return false;
        syncImageInput(dialog, resolution, finder);
        return true;
    }
    if (control.closest('[data-viewfinder]')) {
        if (control.matches('[name="source_crop"]')) return true;
        const resolution = resolutionEditor(dialog);
        const finder = viewfinder(dialog);
        if (control.matches('[data-crop-reset]')) {
            resolution?.matchSourceRatio();
            finder?.restore();
        }
        syncImageInput(dialog, resolution, finder);
        return true;
    }
    if (control.matches('[data-remove-source], select[name="source_id"]')) {
        const source = requiredElement(dialog)('select[name="source_id"]', HTMLSelectElement);
        if (control.matches('[data-remove-source]')) source.value = '';
        delete source.dataset.retainedSource;
        showWorkflowControls(dialog, 'source');
        return true;
    }
    if (control.matches('[data-reset-workflow]')) {
        for (const field of fieldsIn(dialog, '[data-parameter-default]:enabled')) {
            field.value = field.dataset.parameterDefault ?? '';
        }
        const resolution = resolutionEditor(dialog);
        resolution?.reset(true);
        const finder = viewfinder(dialog);
        finder?.resize(resolution?.target() ?? null, true);
        showSettings(dialog, Boolean(finder?.active()));
        syncImageInput(dialog, resolution, finder);
    }
    const batch = control.closest('.jouzetsu-batch-size');
    if (batch) updateBatch(batch);
    if (control.matches('select[name="workflow"]')) showWorkflowControls(dialog, 'workflow');
    return true;
};

/** @param {HTMLDialogElement} dialog */
const currentImageDraft = (dialog, uploading = false) => {
    const form = requiredElement(dialog)('form[data-chat-mutation]', HTMLFormElement);
    const required = requiredElement(form);
    const workflow = required('select[name="workflow"]', HTMLSelectElement);
    const edit = workflow.selectedOptions[0]?.dataset.imageWorkflow;
    const editing = edit !== undefined && (uploading || workflow.value === edit);
    const parameters = new URLSearchParams();
    const controls = required('[data-workflow-controls]', HTMLElement);
    const resolution = resolutionEditor(controls);
    const lockedRatio = resolution?.lockedRatio() ?? controls.dataset.lockedRatio;
    if (lockedRatio) parameters.append('locked_ratio', lockedRatio);
    for (const control of fieldsIn(controls, '[data-workflow-fields]:enabled [name]')) {
        const name = parameterName(control, editing);
        if (!name) continue;
        const unavailable = control instanceof HTMLSelectElement
            ? control.selectedOptions[0]?.dataset.unavailableChoice : undefined;
        const value = control instanceof HTMLInputElement ? resolution?.draftValue(control) : undefined;
        parameters.append(name, unavailable ?? value ?? control.value);
    }
    // The source belongs to the draft even when disabled for generation.
    const source = form.elements.namedItem('source_id');
    if (source instanceof HTMLSelectElement && !uploading) {
        const id = source.dataset.retainedSource ?? source.value;
        parameters.append(source.name, id);
        const crop = form.elements.namedItem('source_crop');
        if (id && crop instanceof HTMLInputElement && crop.value) parameters.append(crop.name, crop.value);
    }
    return {
        chatId: required('[name="chat_id"]', HTMLInputElement).value,
        revision: Number(dialog.dataset.imageDraftRevision),
        value: required('[name="prompt"]', HTMLTextAreaElement).value,
        workflow: editing ? edit : imageWorkflow(workflow),
        parameters: parameters.toString(),
    };
};

const readImageDraft = () => {
    const dialog = imageDialog();
    return dialog && currentImageDraft(dialog);
};

export class ImageDraftController extends DraftController {
    #notices;
    /** @type {Promise<boolean> | null} */
    #upload = null;

    /** @param {Notices} notices @param {() => void} refresh */
    constructor(notices, refresh) {
        super(readImageDraft, (message, isError, action) => {
            notices.announceForForm(imageForm(imageDialog()), message, isError, action);
        }, {
            url: '/chat/image-draft',
            retryAction: RETRY_IMAGE_DRAFT_NOTICE_ACTION,
            onSaved(chatId, revision) {
                const dialog = imageDialog();
                if (!dialog || dialog.closest('#chat-fragment')?.getAttribute('data-chat-id') !== chatId) return;
                dialog.dataset.imageDraftRevision = String(revision);
                if (dialog.hasAttribute('data-workflow-refresh-pending')) refresh();
                if (dialog.querySelector(`[data-notice-action="${RETRY_IMAGE_DRAFT_NOTICE_ACTION}"]`)) {
                    notices.clearForForm(imageForm(dialog));
                }
            },
        });
        this.#notices = notices;
    }

    /** @param {HTMLDialogElement} dialog @param {File} file */
    async uploadSource(dialog, file) {
        if (this.#upload) return;
        this.#upload = this.#saveSource(dialog, file);
        try { await this.#upload; }
        finally { this.#upload = null; }
    }

    /** Wait for the prompt, source file and resulting dimensions together. @override */
    flush() {
        return this.#upload ?? super.flush();
    }

    /** @param {HTMLDialogElement} dialog @param {File} file */
    async #saveSource(dialog, file) {
        const form = imageForm(dialog);
        dialog.inert = true;
        dialog.setAttribute('aria-busy', 'true');
        this.#notices.announceForForm(form, 'Saving image…');
        try {
            if (!await super.flush()) return false;
            await this.serialize(() => this.#attachSource(dialog, file));
            this.#notices.clearForForm(form);
            return await super.flush();
        } catch (error) {
            const message = error instanceof Error ? error.message : 'Could not save the source image';
            this.#notices.announceForForm(form, message, true);
            return false;
        } finally {
            if (!dialog.open) this.#notices.clearForForm(form);
            dialog.inert = false;
            dialog.removeAttribute('aria-busy');
        }
    }

    /** @param {HTMLDialogElement} dialog @param {File} file */
    async #attachSource(dialog, file) {
        if (!dialog.isConnected) return;
        const controls = requiredElement(dialog)('[data-workflow-controls]', HTMLElement);
        const select = controls.querySelector('select[name="source_id"]:enabled');
        if (!(select instanceof HTMLSelectElement)) {
            throw new Error('The workflow changed. Choose a workflow that accepts a source image and retry.');
        }
        // Snapshot the edit inputs without switching the live form until the upload succeeds.
        const draft = currentImageDraft(dialog, true);
        const body = new FormData();
        for (const [name, value] of new URLSearchParams(draft.parameters)) body.append(name, value);
        body.set('chat_id', draft.chatId);
        body.set('draft_revision', String(draft.revision));
        body.set('workflow', draft.workflow);
        body.set('prompt', draft.value);
        body.set('images', file, file.name || 'source');
        const result = await saveImages(`/chats/${draft.chatId}/images`, body);
        if (typeof result.source_id !== 'string' || !result.source_id
            || !isDimension(result.width) || !isDimension(result.height)) {
            throw new Error('The server did not confirm the source image.');
        }
        if (!dialog.isConnected) return;
        if (Number(dialog.dataset.imageDraftRevision) > result.draft_revision) return;
        this.savedRevision(draft.chatId, result.draft_revision);
        if (!controls.isConnected) {
            // Our upload reached the live feed first. Keep the new gallery and the local, unsaved text settings.
            const updated = requiredElement(dialog)('[data-workflow-controls]', HTMLElement);
            if (controls.dataset.workflowSchema !== updated.dataset.workflowSchema) return;
            const images = requiredElement(updated)('select[name="source_id"]', HTMLSelectElement);
            select.replaceChildren(...images.options);
            updated.replaceWith(controls);
        }
        delete select.dataset.retainedSource;
        select.value = result.source_id;
        // The same file may already exist with dimensions recorded before EXIF orientation was applied.
        const option = select.selectedOptions[0] ?? new Option('', result.source_id, true, true);
        option.text = `${file.name || 'Source image'} · ${result.width} × ${result.height}`;
        option.dataset.width = String(result.width);
        option.dataset.height = String(result.height);
        if (!select.value) select.add(option);
        showWorkflowControls(dialog, 'source');
        // Source dimensions are authoritative only after the server has decoded the original.
        if (currentImageDraft(dialog, true).parameters !== draft.parameters) this.handleInput();
    }
}
