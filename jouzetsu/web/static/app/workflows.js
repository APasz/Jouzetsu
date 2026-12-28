import { saveImages } from './images.js';
import { DraftController } from './drafts.js';
import { RETRY_IMAGE_DRAFT_NOTICE_ACTION } from './notices.js';

const imageDialog = () => document.querySelector('[data-image-dialog]');
export const imageForm = (dialog) => dialog?.querySelector('form[data-chat-mutation]');

export const imageWorkflow = (select) => select.value || select.dataset.unavailableWorkflow;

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

export const prepareWorkflowControls = (root) => {
    // Without a minimum, the browser anchors step validation to the value attribute.
    for (const input of root.querySelectorAll('input[data-parameter-default]:not([min], [step="any"])')) {
        if (input.defaultValue === input.dataset.parameterDefault) continue;
        const edit = input.value;
        input.defaultValue = input.dataset.parameterDefault;
        input.value = edit;
    }
};

const prepareAspectRatios = (group, workflow) => {
    const select = group.querySelector('[data-aspect-ratio]');
    if (!select) return;
    const actions = select.parentElement;
    const only = actions.dataset.resizeWorkflow;
    actions.hidden = Boolean(only && only !== workflow);
    if (actions.hidden) return;
    const { width, height } = dimensions(select);
    for (const option of select.options) {
        if (!option.value) continue;
        const { min, max } = ratioBounds(width, height, option.value);
        option.disabled = min > max;
    }
};

export const memoryFormId = (select) => select?.selectedOptions[0]?.dataset.memoryForm;

const parameterName = (field, editing) =>
    (editing ? field.dataset.imageName : field.dataset.textName) ?? field.name;

const activateVariant = (group, editing, workflow) => {
    for (const field of group.querySelectorAll('[data-text-name]')) {
        const name = parameterName(field, editing);
        const disabled = !name;
        if (field.disabled !== disabled) {
            field.disabled = disabled;
            if (field.dataset.dimension) delete group.dataset.area;
        }
        if (name && field.name !== name) field.name = name;
    }
    prepareAspectRatios(group, workflow);
};

export const showWorkflowControls = (dialog) => {
    const select = dialog.querySelector('select[name="workflow"]');
    const option = select.selectedOptions[0];
    const formId = memoryFormId(select);
    for (const action of dialog.querySelector('[data-memory-actions]').children) {
        action.hidden = action.dataset.memoryForm !== formId;
    }
    const controls = dialog.querySelector('[data-workflow-controls]');
    const picker = controls.querySelector('[data-source-picker]');
    const primary = option?.dataset.textWorkflow;
    const selected = primary ?? imageWorkflow(select);
    const editing = Boolean(primary && picker?.querySelector('select').value);
    const workflow = editing ? option.dataset.imageWorkflow : selected;
    if (primary && option.value !== workflow) option.value = workflow;
    for (const group of controls.querySelectorAll('[data-workflow-fields]')) {
        const inactive = group.dataset.workflowFields !== selected;
        if (group.disabled !== inactive) group.disabled = group.hidden = inactive;
        if (!inactive) activateVariant(group, editing, workflow);
    }
    if (picker) {
        picker.disabled = picker.hidden = !primary && !controls.querySelector('[data-requires-source]:enabled');
        showSource(picker, Boolean(primary));
    }
    controls.hidden = !controls.querySelector('[data-parameter-default]:enabled, [data-source-picker]:enabled');
};

const showSource = (picker, paired) => {
    const preview = picker.querySelector('img');
    const select = picker.querySelector('select');
    const id = select.value;
    select.required = !paired;
    if (paired) select.options[0].label = select.dataset.noSourceLabel;
    else select.options[0].removeAttribute('label');
    picker.querySelector('[data-source-hint]').hidden = !paired || Boolean(id);
    picker.querySelector('[data-source-notice]').hidden = paired && !id;
    picker.querySelector('[data-remove-source]').hidden = !id;
    preview.hidden = picker.disabled || !id;
    if (preview.hidden) preview.removeAttribute('src');
    else {
        const url = `/images/${id}?thumbnail=1`;
        if (preview.getAttribute('src') !== url) preview.src = url;
    }
};

const dimension = (group, axis) => {
    const input = group.querySelector(`[data-dimension="${axis}"]:enabled`);
    const min = Number(input.min);
    const step = Number(input.step);
    const max = min + step * Math.floor((Number(input.max) - min) / step);
    return { input, min, max, step };
};

const dimensions = (control) => {
    const group = control.closest('[data-workflow-fields]');
    return { group, width: dimension(group, 'width'), height: dimension(group, 'height') };
};

const ratioBounds = (width, height, ratio) => {
    const [a, b] = ratio.split(':').map(Number);
    const min = Math.max(width.min / a, height.min / b);
    const max = Math.min(width.max / a, height.max / b);
    return { a, b, min, max };
};

const snapDimension = ({ input, min, max, step }, value) => {
    const snapped = min + step * Math.round((value - min) / step);
    input.valueAsNumber = Math.max(min, Math.min(max, snapped));
};

const resize = (control) => {
    const { group, width, height } = dimensions(control);
    if (!width.input.reportValidity() || !height.input.reportValidity()) return false;
    const w = width.input.valueAsNumber;
    const h = height.input.valueAsNumber;
    let x = h;
    let y = w;
    if (control.matches('[data-aspect-ratio]')) {
        if (!control.value) return false;
        const { a, b, min, max } = ratioBounds(width, height, control.value);
        // Retain the original area through repeated preset changes to avoid rounding drift.
        group.dataset.area ??= String(w * h);
        const scale = Math.sqrt(Number(group.dataset.area) / (a * b));
        const bounded = Math.max(min, Math.min(max, scale));
        x = a * bounded;
        y = b * bounded;
    }
    snapDimension(width, x);
    snapDimension(height, y);
    return true;
};

export const handleWorkflowInput = (dialog, control) => {
    if (control.matches('[data-source-file]')) return false;
    if (control.matches('[data-aspect-ratio]')) {
        const changed = resize(control);
        control.value = '';
        return changed;
    }
    if (control.matches('[data-swap-dimensions]')) return resize(control);
    if (control.matches('[data-remove-source], select[name="source_id"]')) {
        const source = control.closest('[data-source-picker]').querySelector('select');
        if (control.matches('[data-remove-source]')) source.value = '';
        delete source.dataset.retainedSource;
        showWorkflowControls(dialog);
        return true;
    }
    if (control.matches('[data-dimension]')) delete control.closest('fieldset').dataset.area;
    if (control.matches('[data-reset-workflow]')) {
        for (const field of dialog.querySelectorAll('[data-parameter-default]:enabled')) {
            field.value = field.dataset.parameterDefault;
            delete field.closest('fieldset').dataset.area;
        }
    }
    if (control.matches('select[name="workflow"]')) showWorkflowControls(dialog);
    return true;
};

const currentImageDraft = (dialog = imageDialog(), uploading = false) => {
    if (!dialog) return null;
    const fields = imageForm(dialog).elements;
    const workflow = fields.namedItem('workflow');
    const edit = workflow.selectedOptions[0]?.dataset.imageWorkflow;
    const editing = Boolean(edit && (uploading || workflow.value === edit));
    const parameters = new URLSearchParams();
    for (const control of dialog.querySelectorAll('[data-workflow-fields]:enabled [name]')) {
        const name = parameterName(control, editing);
        if (!name) continue;
        const unavailable = control.selectedOptions?.[0]?.dataset.unavailableChoice;
        parameters.append(name, unavailable ?? control.value);
    }
    // The source belongs to the draft even when disabled for generation.
    const source = fields.namedItem('source_id');
    if (source && !uploading) parameters.append(source.name, source.dataset.retainedSource ?? source.value);
    return {
        chatId: fields.namedItem('chat_id').value,
        revision: Number(dialog.dataset.imageDraftRevision),
        value: fields.namedItem('prompt').value,
        workflow: editing ? edit : imageWorkflow(workflow),
        parameters: parameters.toString(),
    };
};

export const uploadSource = async (dialog, file, drafts, notices) => {
    if (dialog.inert) return;
    const form = imageForm(dialog);
    dialog.inert = true;
    dialog.setAttribute('aria-busy', 'true');
    notices.announceForForm(form, 'Saving image…');
    try {
        if (!await drafts.preserve()) return;
        await drafts.serialize(async () => {
            if (!dialog.isConnected) return;
            if (!dialog.querySelector('[data-source-picker]:enabled')) {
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
            if (!result.source_id) throw new Error('The server did not confirm the source image.');
            if (!dialog.isConnected) return;
            notices.clearForForm(form);
            if (Number(dialog.dataset.imageDraftRevision) > result.draft_revision) return;
            drafts.savedRevision(draft.chatId, result.draft_revision);
            const picker = dialog.querySelector('[data-source-picker]');
            if (!picker) return;
            const select = picker.querySelector('select');
            delete select.dataset.retainedSource;
            select.value = result.source_id;
            if (!select.value) select.add(new Option(file.name || 'Source image', result.source_id, true, true));
            showWorkflowControls(dialog);
        });
    } catch (error) {
        notices.announceForForm(form, error instanceof Error ? error.message : 'Could not save the source image', true);
    } finally {
        dialog.inert = false;
        dialog.removeAttribute('aria-busy');
    }
};

export const createImageDrafts = (notices, refresh) => new DraftController(currentImageDraft, (message, isError, action) => {
    const form = imageForm(imageDialog());
    if (form) notices.announceForForm(form, message, isError, action);
    else notices.announce(message, isError, action);
}, {
    url: '/chat/image-draft',
    retryAction: RETRY_IMAGE_DRAFT_NOTICE_ACTION,
    onSaved(chatId, revision) {
        const dialog = imageDialog();
        if (dialog?.closest('#chat-fragment')?.dataset.chatId === chatId) {
            dialog.dataset.imageDraftRevision = String(revision);
            if (dialog.hasAttribute('data-workflow-refresh-pending')) refresh();
            if (dialog.querySelector(`[data-notice-action="${RETRY_IMAGE_DRAFT_NOTICE_ACTION}"]`)) {
                notices.clearForForm(imageForm(dialog));
            }
        }
    },
});

