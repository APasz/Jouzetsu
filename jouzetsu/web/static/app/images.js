import { csrfHeaders } from './forms.js';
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
};

export const showWorkflowControls = (dialog) => {
    const select = dialog.querySelector('select[name="workflow"]');
    const selected = imageWorkflow(select);
    const backend = select.selectedOptions[0]?.dataset.memoryBackend;
    for (const action of dialog.querySelector('[data-memory-actions]').children) {
        action.hidden = action.dataset.memoryBackend !== backend;
    }
    const controls = dialog.querySelector('[data-workflow-controls]');
    for (const group of controls.querySelectorAll('[data-workflow-fields]')) {
        group.disabled = group.hidden = group.dataset.workflowFields !== selected;
    }
    controls.hidden = !controls.querySelector('[data-workflow-fields]:enabled [data-parameter-default]');
};

const activeParameters = (dialog) => dialog.querySelectorAll('[data-workflow-fields]:enabled [name]');

const currentImageDraft = () => {
    const dialog = imageDialog();
    if (!dialog) return null;
    const fields = imageForm(dialog).elements;
    const parameters = new URLSearchParams();
    for (const control of activeParameters(dialog)) {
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

export class ImageController {
    #announce;
    #syncPrimary;
    #drafts;
    #refresh = async () => {};
    #queue = Promise.resolve(true);
    #pending = 0;
    #failed = [];

    constructor({ announce, syncPrimary, drafts }) {
        this.#announce = announce;
        this.#syncPrimary = syncPrimary;
        this.#drafts = drafts;
        document.addEventListener('paste', (event) => {
            const files = event.clipboardData?.files;
            if (!files?.length || !this.#uploadTarget(event, '.jouzetsu-composer')) return;
            event.preventDefault();
            this.#attachFiles(files);
        });
        document.addEventListener('dragover', (event) => {
            if (!event.dataTransfer?.types.includes('Files') || !this.#uploadTarget(event)) return;
            event.preventDefault();
            event.dataTransfer.dropEffect = 'copy';
            document.querySelector('.jouzetsu-composer')?.classList.add('is-image-dragover');
        });
        document.addEventListener('dragleave', (event) => {
            if (event.relatedTarget instanceof Element && event.relatedTarget.closest('#chat-fragment')) return;
            document.querySelector('.jouzetsu-composer')?.classList.remove('is-image-dragover');
        });
        document.addEventListener('drop', (event) => {
            document.querySelector('.jouzetsu-composer')?.classList.remove('is-image-dragover');
            if (!event.dataTransfer?.files.length || !this.#uploadTarget(event)) return;
            event.preventDefault();
            this.#attachFiles(event.dataTransfer.files);
        });
    }

    setRefresh(refresh) {
        this.#refresh = refresh;
    }

    get isUploading() {
        return this.#pending > 0;
    }

    get hasFailedAttachments() {
        return this.#failed.length > 0;
    }

    synchronize() {
        document.querySelectorAll('[data-image-upload-pending]').forEach((hint) => { hint.hidden = !this.isUploading; });
        this.#syncPrimary();
        const form = this.#uploadForm();
        for (const failed of this.#failed) {
            if (form?.dataset.chatId === failed.chatId) document.querySelector('.jouzetsu-composer')?.append(failed.node);
            else failed.node.remove();
        }
    }

    async flush() {
        let succeeded = true;
        let queue;
        do {
            queue = this.#queue;
            const batchSucceeded = await queue;
            succeeded = batchSucceeded && succeeded;
        } while (queue !== this.#queue);
        return succeeded;
    }

    handleChange(control) {
        if (!(control instanceof HTMLInputElement) || control.type !== 'file') return;
        const form = control.form;
        if (!(form instanceof HTMLFormElement) || form.dataset.imageUploadForm !== 'true' || !control.files?.length) return;
        form.requestSubmit();
    }

    handleClick(target) {
        const reset = target.closest('[data-reset-workflow]');
        if (reset) {
            for (const control of activeParameters(reset.closest('dialog'))) {
                control.value = control.dataset.parameterDefault;
            }
            reset.dispatchEvent(new Event('input', { bubbles: true }));
            return true;
        }
        const button = target.closest('[data-image-picker]');
        if (!(button instanceof HTMLButtonElement)) return false;
        const input = button.parentElement?.querySelector('input[type="file"]');
        if (!(input instanceof HTMLInputElement)) return false;
        input.click();
        return true;
    }

    handleSubmit(form, submitter) {
        if (form.dataset.imageUploadForm !== 'true') return false;
        const isRemoval = submitter instanceof HTMLButtonElement && submitter.hasAttribute('formaction');
        const action = isRemoval ? submitter.formAction : form.action;
        this.#enqueue(action, isRemoval ? new URLSearchParams() : new FormData(form));
        const input = form.elements.namedItem('images');
        if (input instanceof HTMLInputElement) input.value = '';
        return true;
    }

    #uploadForm() {
        return document.querySelector('[data-image-upload-form]');
    }

    #uploadTarget(event, scope = '#chat-fragment') {
        const target = event.target;
        if (!(target instanceof Element) || !target.closest(scope)) return false;
        if (!target.closest('dialog')) return Boolean(this.#uploadForm());
        // Block file navigation while leaving normal text paste intact.
        if (event.type === 'dragover' || event.type === 'drop') {
            event.preventDefault();
            event.dataTransfer.dropEffect = 'none';
        }
        return false;
    }

    /** @param {FileList} files */
    #attachFiles(files) {
        const form = this.#uploadForm();
        if (!(form instanceof HTMLFormElement)) return;
        const body = new FormData();
        for (const file of files) {
            // Android keyboard images can arrive unnamed. An empty filename means no upload to the server.
            const name = file.name || (file.type.startsWith('image/') ? file.type.replace('/', '.') : 'image');
            body.append('images', file, name);
        }
        this.#enqueue(form.action, body);
    }

    #retainFailed(action, body) {
        if (!(body instanceof FormData)) return;
        const files = body.getAll('images').filter((file) => file instanceof File);
        if (!files.length) return;
        const chatId = new URL(action, location.href).pathname.split('/')[2];
        const node = document.createElement('div');
        node.className = 'jouzetsu-dialog-feedback is-error';
        node.dataset.failedAttachments = 'true';
        const label = document.createElement('p');
        label.textContent = 'These attachments were not accepted. They remain in this browser for retry or download.';
        node.append(label);
        const urls = files.map((file) => {
            const url = URL.createObjectURL(file);
            const link = document.createElement('a');
            link.href = url; link.download = file.name; link.textContent = file.name;
            node.append(link, document.createTextNode(' '));
            return url;
        });
        const failed = {chatId, node};
        this.#failed.push(failed);
        const remove = () => {
            this.#failed = this.#failed.filter((entry) => entry !== failed);
            urls.forEach((url) => URL.revokeObjectURL(url)); node.remove();
            if (!this.isUploading) this.#queue = Promise.resolve(true);
        };
        for (const [text, actionCallback] of [
            ['Retry attachments', () => { remove(); this.#enqueue(action, body); }],
            ['Discard pending attachments', remove],
        ]) {
            const button = document.createElement('button');
            button.type = 'button'; button.className = 'jouzetsu-button'; button.textContent = text;
            button.addEventListener('click', actionCallback); node.append(button);
        }
    }

    #enqueue(action, body) {
        if (!this.isUploading) this.#queue = Promise.resolve(true);
        this.#pending += 1;
        this.synchronize();
        this.#queue = this.#queue.then(async (succeeded) => {
            try {
                if (!await this.#drafts.flush()) { this.#retainFailed(action, body); return false; }
                return await this.#drafts.serialize(async () => {
                    const form = this.#uploadForm();
                    if (form?.dataset.chatId !== new URL(action, location.href).pathname.split('/')[2]) throw new Error('Return to the original chat to retry these attachments');
                    for (const name of ['chat_id', 'revision', 'draft_revision']) {
                        const value = form?.elements.namedItem(name)?.value;
                        if (value !== undefined) body.set(name, value);
                    }
                    const response = await window.fetch(action, {
                        method: 'POST', headers: csrfHeaders(), body, cache: 'no-store',
                    });
                    if (!response.ok) throw new Error(response.status === 403 ? 'Image upload is not allowed' : 'Could not save images');
                    const error = new URL(response.url, window.location.origin).searchParams.get('error');
                    if (error) throw new Error(error);
                    const result = await response.json();
                    this.#drafts.savedRevision(body.get('chat_id'), result.draft_revision);
                    await this.#refresh();
                    return succeeded;
                });
            } catch (error) {
                this.#retainFailed(action, body);
                this.#announce(error instanceof Error ? error.message : 'Could not save images', true);
                return false;
            } finally {
                this.#pending -= 1;
                this.synchronize();
            }
        });
    }
}
