// @ts-check
import { byId } from './dom.js';
import { readDraftReceipt } from './drafts.js';
import { csrfHeaders } from './forms.js';
import { resolutionEditor } from './resolution.js';

/** @type {WeakMap<HTMLImageElement, string>} */
const queuedPreviews = new WeakMap();

/** @param {EventTarget | null} image */
const handleImageResult = (image) => {
    if (!(image instanceof HTMLImageElement) || !image.complete) return;
    if (image.hasAttribute('data-image-preview')) {
        // A frame can expire in transit. Keep the saved gallery or pending dots until a frame loads.
        image.hidden = !image.naturalWidth;
        const next = queuedPreviews.get(image);
        if (next) {
            queuedPreviews.delete(image);
            image.src = next;
        }
        return;
    }
    if (image.naturalWidth || image.hidden || !image.closest('.jouzetsu-image-preview')) return;
    const placeholder = document.createElement('span');
    placeholder.textContent = `Image unavailable: ${image.alt}`;
    placeholder.className = 'jouzetsu-form-help';
    image.hidden = true;
    image.after(placeholder);
};

/** @typedef {FormData | URLSearchParams} ImageBody */

/** @param {string} action @param {ImageBody} body */
export const saveImages = async (action, body) => {
    const response = await window.fetch(action, {
        method: 'POST', headers: csrfHeaders(), body, cache: 'no-store',
    });
    if (response.status === 403) throw new Error('Image upload is not allowed');
    if (response.status === 409) throw new Error('Draft changed elsewhere. Reload before retrying this upload.');
    if (!response.ok) throw new Error('Could not save images');
    const error = new URL(response.url, window.location.origin).searchParams.get('error');
    if (error) throw new Error(error);
    return readDraftReceipt(response);
};

export class ImageController {
    #announce;
    #syncPrimary;
    #drafts;
    #uploadSource;
    #refresh = async () => {};
    #queue = Promise.resolve(true);
    #pending = 0;
    /** @type {{chatId: string, node: HTMLDivElement}[]} */
    #failed = [];

    /**
     * @param {{
     *     announce: (message: string, isError: boolean) => void,
     *     syncPrimary: () => void,
     *     drafts: import('./drafts.js').DraftController,
     *     uploadSource: (dialog: HTMLDialogElement, file: File) => Promise<void>,
     * }} options
     */
    constructor({ announce, syncPrimary, drafts, uploadSource }) {
        this.#announce = announce;
        this.#syncPrimary = syncPrimary;
        this.#drafts = drafts;
        this.#uploadSource = uploadSource;
        for (const type of ['load', 'error']) {
            document.addEventListener(type, (event) => handleImageResult(event.target), true);
        }
        document.querySelectorAll('.jouzetsu-image-preview img, [data-image-preview]').forEach(handleImageResult);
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

    /** @param {() => Promise<void>} refresh */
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
        for (const hint of document.querySelectorAll('[data-image-upload-pending]')) {
            if (hint instanceof HTMLElement) hint.hidden = !this.isUploading;
        }
        this.#syncPrimary();
        const form = this.#uploadForm();
        for (const failed of this.#failed) {
            if (form?.dataset.chatId === failed.chatId) document.querySelector('.jouzetsu-composer')?.append(failed.node);
            else failed.node.remove();
        }
    }

    /** @param {HTMLElement} current @param {Element} next */
    retainMessageState(current, next) {
        if (current.querySelector('.jouzetsu-image-prompt[open]')) {
            next.querySelector('.jouzetsu-image-prompt')?.setAttribute('open', '');
        }
        const incoming = next.querySelector('[data-image-preview]');
        if (!(incoming instanceof HTMLImageElement) || !incoming.dataset.imagePreview) return;
        // A full refresh must respect the same in-flight request as a progress update.
        const preview = this.syncPreview(incoming.dataset.imagePreview, incoming.getAttribute('src') ?? undefined);
        if (!preview) return;
        incoming.hidden = preview.hidden;
        const loading = preview.getAttribute('src');
        if (loading) incoming.setAttribute('src', loading);
    }

    /**
     * @param {string} jobId
     * @param {string | undefined} url
     * @returns {HTMLImageElement | null} The rendered preview for this job, if present.
     */
    syncPreview(jobId, url) {
        const preview = byId('generation-preview');
        if (!(preview instanceof HTMLImageElement) || preview.dataset.imagePreview !== jobId) return null;
        queuedPreviews.delete(preview);
        if (preview.getAttribute('src') === (url ?? null)) return preview;
        if (!url) {
            preview.hidden = true;
            preview.removeAttribute('src');
        } else if (preview.complete) {
            preview.src = url;
        } else {
            // Replacing an in-flight request at every step can starve slow connections.
            queuedPreviews.set(preview, url);
        }
        return preview;
    }

    async flush() {
        let succeeded = true;
        /** @type {Promise<boolean>} */
        let queue;
        do {
            queue = this.#queue;
            const batchSucceeded = await queue;
            succeeded = batchSucceeded && succeeded;
        } while (queue !== this.#queue);
        return succeeded;
    }

    /** @param {Element} control */
    handleChange(control) {
        if (!(control instanceof HTMLInputElement) || control.type !== 'file') return;
        const file = control.files?.item(0);
        if (!file) return;
        if (control.matches('[data-source-file]')) {
            const dialog = control.closest('dialog');
            if (!dialog) throw new Error('Missing source image dialog');
            void this.#uploadSource(dialog, file);
            control.value = '';
            return;
        }
        const form = control.form;
        if (form?.dataset.imageUploadForm === 'true') form.requestSubmit();
    }

    /** @param {Element} target */
    handleClick(target) {
        const generate = target.closest('[data-generate-image]');
        if (generate instanceof HTMLButtonElement && generate.form) {
            return resolutionEditor(generate.form)?.prepareSubmission() === false;
        }
        const stepper = target.closest('[data-batch-step]');
        if (stepper instanceof HTMLButtonElement) {
            const input = stepper.parentElement?.querySelector('input');
            if (!input) throw new Error('Missing batch size input');
            if (stepper.dataset.batchStep === 'plus') input.stepUp();
            else input.stepDown();
            input.dispatchEvent(new Event('input', { bubbles: true }));
            return true;
        }
        const action = target.closest('[data-reset-workflow], [data-remove-source]');
        if (action) {
            action.dispatchEvent(new Event('input', { bubbles: true }));
            return true;
        }
        const button = target.closest('[data-image-picker], [data-source-upload]');
        if (!(button instanceof HTMLButtonElement)) return false;
        const input = button.parentElement?.querySelector('input[type="file"]');
        if (!(input instanceof HTMLInputElement)) return false;
        input.click();
        return true;
    }

    /** @param {HTMLFormElement} form @param {HTMLElement | null} submitter */
    handleSubmit(form, submitter) {
        if (form.dataset.imageUploadForm !== 'true') return false;
        const isRemoval = submitter instanceof HTMLButtonElement && submitter.hasAttribute('formaction');
        const action = isRemoval ? submitter.formAction : form.action;
        this.#enqueue(action, isRemoval ? new URLSearchParams() : new FormData(form));
        const input = form.elements.namedItem('images');
        if (input instanceof HTMLInputElement) input.value = '';
        return true;
    }

    /** @returns {HTMLFormElement | null} */
    #uploadForm() {
        return document.querySelector('[data-image-upload-form]');
    }

    /** @param {ClipboardEvent | DragEvent} event */
    #uploadTarget(event, scope = '#chat-fragment') {
        const target = event.target;
        if (!(target instanceof Element) || !target.closest(scope)) return false;
        const dialog = target.closest('dialog');
        if (!dialog) return Boolean(this.#uploadForm());
        const transfer = event instanceof DragEvent ? event.dataTransfer : event.clipboardData;
        if (!transfer) return false;
        if (dialog.querySelector('[data-source-picker]:enabled')) {
            const { files } = transfer;
            event.preventDefault();
            if (event.type === 'dragover') transfer.dropEffect = 'copy';
            else if (files.length === 1 && files[0]) void this.#uploadSource(dialog, files[0]);
            else this.#announce('Choose one source image.', true);
            return false;
        }
        // Block file navigation while leaving normal text paste intact.
        if (event instanceof DragEvent) {
            event.preventDefault();
            transfer.dropEffect = 'none';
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

    /** @param {string} chatId @param {string} action @param {ImageBody} body */
    #retainFailed(chatId, action, body) {
        if (!(body instanceof FormData)) return;
        const files = body.getAll('images').filter((file) => file instanceof File);
        if (!files.length) return;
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
        /** @type {[string, () => void][]} */
        const actions = [
            ['Retry attachments', () => { remove(); this.#enqueue(action, body); }],
            ['Discard pending attachments', remove],
        ];
        for (const [text, actionCallback] of actions) {
            const button = document.createElement('button');
            button.type = 'button'; button.className = 'jouzetsu-button'; button.textContent = text;
            button.addEventListener('click', actionCallback); node.append(button);
        }
    }

    /** @param {string} action @param {ImageBody} body */
    #enqueue(action, body) {
        const chatId = new URL(action, location.href).pathname.split('/')[2];
        if (!chatId) throw new Error('Missing chat ID in the attachment URL');
        if (!this.isUploading) this.#queue = Promise.resolve(true);
        this.#pending += 1;
        this.synchronize();
        this.#queue = this.#queue.then(async (succeeded) => {
            try {
                if (!await this.#drafts.flush()) {
                    this.#retainFailed(chatId, action, body);
                    return false;
                }
                return await this.#drafts.serialize(async () => {
                    const form = this.#uploadForm();
                    if (!form || form.dataset.chatId !== chatId) {
                        throw new Error('Return to the original chat to retry these attachments');
                    }
                    for (const name of ['chat_id', 'revision', 'draft_revision']) {
                        const input = form.elements.namedItem(name);
                        if (!(input instanceof HTMLInputElement)) throw new Error(`Missing attachment field: ${name}`);
                        body.set(name, input.value);
                    }
                    const result = await saveImages(action, body);
                    this.#drafts.savedRevision(chatId, result.draft_revision);
                    await this.#refresh();
                    return succeeded;
                });
            } catch (error) {
                this.#retainFailed(chatId, action, body);
                this.#announce(error instanceof Error ? error.message : 'Could not save images', true);
                return false;
            } finally {
                this.#pending -= 1;
                this.synchronize();
            }
        });
    }
}
