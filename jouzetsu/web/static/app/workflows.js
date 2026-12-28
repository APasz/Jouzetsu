import { saveImages } from './images.js';
import { DraftController } from './drafts.js';
import { RETRY_IMAGE_DRAFT_NOTICE_ACTION } from './notices.js';

const imageDialog = () => document.querySelector('[data-image-dialog]');
export const imageForm = (dialog) => dialog?.querySelector('form[data-chat-mutation]');

export const imageWorkflow = (select) => select.value || select.dataset.unavailableWorkflow;

export const prepareWorkflowControls = (root) => {
    // Without a minimum, the browser anchors step validation to the value attribute.
    for (const input of root.querySelectorAll('input[data-parameter-default]:not([min], [step="any"])')) {
        if (input.defaultValue === input.dataset.parameterDefault) continue;
        const edit = input.value;
        input.defaultValue = input.dataset.parameterDefault;
        input.value = edit;
    }
    for (const select of root.querySelectorAll('[data-aspect-ratio]')) {
        const { width, height } = dimensions(select);
        for (const option of select.options) {
            if (!option.value) continue;
            const { min, max } = ratioBounds(width, height, option.value);
            option.disabled = min > max;
        }
    }
};

export const memoryFormId = (select) => select?.selectedOptions[0]?.dataset.memoryForm;

export const showWorkflowControls = (dialog) => {
    const select = dialog.querySelector('select[name="workflow"]');
    const selected = imageWorkflow(select);
    const formId = memoryFormId(select);
    for (const action of dialog.querySelector('[data-memory-actions]').children) {
        action.hidden = action.dataset.memoryForm !== formId;
    }
    const controls = dialog.querySelector('[data-workflow-controls]');
    for (const group of controls.querySelectorAll('[data-workflow-fields]')) {
        group.disabled = group.hidden = group.dataset.workflowFields !== selected;
    }
    const picker = controls.querySelector('[data-source-picker]');
    if (picker) {
        picker.disabled = picker.hidden = !controls.querySelector('[data-requires-source]:enabled');
        showSource(picker);
    }
    controls.hidden = !controls.querySelector('fieldset:enabled [data-parameter-default], [data-source-picker]:enabled');
};

const showSource = (picker) => {
    const preview = picker.querySelector('img');
    const id = picker.querySelector('select').value;
    picker.querySelector('[data-remove-source]').hidden = !id;
    preview.hidden = picker.disabled || !id;
    if (preview.hidden) preview.removeAttribute('src');
    else {
        const url = `/images/${id}?thumbnail=1`;
        if (preview.getAttribute('src') !== url) preview.src = url;
    }
};

const dimension = (group, axis) => {
    const input = group.querySelector(`[data-dimension="${axis}"]`);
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
    if (control.matches('[data-remove-source]')) {
        const picker = control.closest('[data-source-picker]');
        picker.querySelector('select').value = '';
        showSource(picker);
        return true;
    }
    if (control.matches('[data-dimension]')) delete control.closest('fieldset').dataset.area;
    if (control.matches('[data-reset-workflow]')) {
        for (const field of dialog.querySelectorAll('fieldset:enabled [data-parameter-default]')) {
            field.value = field.dataset.parameterDefault;
            delete field.closest('fieldset').dataset.area;
        }
    }
    if (control.matches('select[name="workflow"]')) showWorkflowControls(dialog);
    if (control.matches('select[name="source_id"]')) showSource(control.closest('fieldset'));
    return true;
};

const currentImageDraft = (dialog = imageDialog()) => {
    if (!dialog) return null;
    const fields = imageForm(dialog).elements;
    const parameters = new URLSearchParams();
    // The source belongs to the draft even when disabled for generation.
    for (const control of dialog.querySelectorAll('[data-workflow-fields]:enabled [name], [data-source-picker] select')) {
        const unavailable = control.selectedOptions?.[0]?.dataset.unavailableChoice;
        parameters.append(control.name, unavailable ?? control.value);
    }
    return {
        chatId: fields.namedItem('chat_id').value,
        revision: Number(dialog.dataset.imageDraftRevision),
        value: fields.namedItem('prompt').value,
        workflow: imageWorkflow(fields.namedItem('workflow')),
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
                throw new Error('The workflow changed. Choose an image-to-image workflow and retry.');
            }
            const draft = currentImageDraft(dialog);
            const body = new FormData();
            for (const [name, value] of new URLSearchParams(draft.parameters)) {
                if (name !== 'source_id') body.append(name, value);
            }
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
            select.value = result.source_id;
            if (!select.value) select.add(new Option(file.name || 'Source image', result.source_id, true, true));
            showSource(picker);
        });
    } catch (error) {
        notices.announceForForm(form, error instanceof Error ? error.message : 'Could not save the source image', true);
    } finally {
        dialog.inert = false;
        dialog.removeAttribute('aria-busy');
    }
};

export const createImageDrafts = (notices) => new DraftController(currentImageDraft, (message, isError, action) => {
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
            if (dialog.querySelector(`[data-notice-action="${RETRY_IMAGE_DRAFT_NOTICE_ACTION}"]`)) {
                notices.clearForForm(imageForm(dialog));
            }
        }
    },
});

