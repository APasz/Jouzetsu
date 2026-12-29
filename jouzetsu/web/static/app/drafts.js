// @ts-check
import { CSRF_FORM_FIELD, csrfToken } from './forms.js';
import { isJsonObject, isNonNegativeInteger } from './json.js';
import { RETRY_DRAFT_NOTICE_ACTION } from './notices.js';

const DRAFT_SAVE_DELAY_MS = 250;
const discardResult = () => {};

/** @typedef {{chatId: string, revision: number, value: string, workflow?: string, parameters?: string}} DraftSnapshot */

/** @param {unknown} value @returns {value is Record<string, unknown> & {draft_revision: number}} */
const isDraftReceipt = value => isJsonObject(value) && isNonNegativeInteger(value.draft_revision);

/** @param {Response} response */
export const readDraftReceipt = async response => {
    /** @type {unknown} */
    const receipt = await response.json();
    if (!isDraftReceipt(receipt)) throw new Error('The server did not confirm the draft revision.');
    return receipt;
};

/** @param {string} chatId @param {number} revision */
const updateComposerRevision = (chatId, revision) => {
    const shell = document.getElementById('chat-fragment');
    if (shell?.dataset.chatId === chatId) shell.dataset.draftRevision = String(revision);
    for (const input of document.querySelectorAll(`form[data-chat-id="${chatId}"] input[name="draft_revision"]`)) {
        if (input instanceof HTMLInputElement) input.value = String(revision);
    }
};

export class DraftController {
    #timer = 0;
    #queue = Promise.resolve();
    #dirty = false;
    #savingDraft = false;
    #suppressPageHide = false;
    /** @type {() => DraftSnapshot | null} */
    #currentDraft;
    #announce;
    #url;
    #onSaved;
    #retryAction;
    /** @type {Map<string, number>} */
    #revisions = new Map();
    #conflicted = false;

    /**
     * @param {() => DraftSnapshot | null} currentDraft
     * @param {(message: string, isError: boolean, action: import('./notices.js').NoticeAction) => void} announce
     * @param {{url?: string, onSaved?: typeof updateComposerRevision, retryAction?: import('./notices.js').RetryAction}} [options]
     */
    constructor(currentDraft, announce, {
        url = '/chat/draft', onSaved = updateComposerRevision, retryAction = RETRY_DRAFT_NOTICE_ACTION,
    } = {}) {
        this.#currentDraft = currentDraft;
        this.#announce = announce;
        this.#url = url;
        this.#onSaved = onSaved;
        this.#retryAction = retryAction;
    }

    get isDirty() {
        return this.#dirty;
    }

    markClean() { this.#dirty = false; this.#conflicted = false; }

    /** @param {string} chatId @param {number} revision @param {() => void} refresh */
    observeRevision(chatId, revision, refresh) {
        // A newer remote edit can arrive while the acknowledgement of our save is in flight.
        if (!this.#dirty) return;
        const known = this.#revisions.get(chatId);
        if (known === undefined || revision <= known) return;
        void this.#queue.then(() => {
            if (!this.#dirty && revision > (this.#revisions.get(chatId) ?? known)) refresh();
        });
    }

    handleInput() {
        if (!this.#dirty) {
            const draft = this.#currentDraft();
            if (draft) this.#revisions.set(draft.chatId, draft.revision);
            this.#dirty = true;
        }
        // Coalesce input without postponing shared updates during continuous typing.
        if (this.#timer || this.#savingDraft) return;
        this.#timer = window.setTimeout(() => {
            this.#timer = 0;
            const draft = this.#currentDraft();
            if (!draft) return;
            this.#savingDraft = true;
            void this.#queueDraft(draft)
                .catch(() => this.#reportFailure())
                .finally(() => {
                    this.#savingDraft = false;
                    if (this.#dirty && !this.#isCurrent(draft)) this.handleInput();
                });
        }, DRAFT_SAVE_DELAY_MS);
    }

    async flush() {
        if (this.#timer) {
            window.clearTimeout(this.#timer);
            this.#timer = 0;
        }
        if (!this.#dirty) return true;
        const draft = this.#currentDraft();
        if (!draft) {
            this.#reportFailure();
            return false;
        }
        try {
            await this.#queueDraft(draft);
            return true;
        } catch {
            this.#reportFailure();
            return false;
        }
    }

    deferPageHide() {
        this.#suppressPageHide = true;
    }

    persistOnPageHide() {
        if (this.#suppressPageHide || this.#conflicted || !this.#dirty) return;
        if (this.#timer) {
            window.clearTimeout(this.#timer);
            this.#timer = 0;
        }
        const draft = this.#currentDraft();
        if (!draft || !csrfToken()) return;
        if (navigator.sendBeacon?.(this.#url, this.#body(draft))) return;
        void this.#persist(draft, true);
    }

    #reportFailure() {
        const message = this.#conflicted
            ? 'Draft changed elsewhere. Copy your local edits before reloading.'
            : 'Could not save the current draft';
        this.#announce(message, true, this.#conflicted ? '' : this.#retryAction);
    }

    /** @param {DraftSnapshot} draft */
    #isCurrent(draft) {
        const current = this.#currentDraft();
        return Boolean(current && current.chatId === draft.chatId
            && current.value === draft.value && current.workflow === draft.workflow
            && current.parameters === draft.parameters);
    }

    /** @template T @param {() => Promise<T>} operation */
    serialize(operation) {
        const write = this.#queue.then(operation);
        // Only the caller needs the response or error. Later writes wait for settlement.
        this.#queue = write.then(discardResult, discardResult);
        return write;
    }

    /** @param {string} chatId @param {number} revision */
    savedRevision(chatId, revision) {
        this.#revisions.set(chatId, revision);
        this.#onSaved(chatId, revision);
    }

    /** @param {DraftSnapshot} draft */
    #queueDraft(draft) {
        return this.serialize(async () => {
            // Closing or submitting can flush an autosave already in flight.
            if (!this.#dirty) return;
            await this.#persist(draft);
            if (this.#isCurrent(draft)) this.#dirty = false;
        });
    }

    /** @param {DraftSnapshot} draft */
    #body(draft) {
        const revision = this.#revisions.get(draft.chatId) ?? draft.revision;
        const body = new URLSearchParams(draft.parameters);
        body.set('chat_id', draft.chatId);
        body.set('draft', draft.value);
        body.set('draft_revision', String(revision));
        body.set(CSRF_FORM_FIELD, csrfToken());
        if (draft.workflow !== undefined) body.set('workflow', draft.workflow);
        return body;
    }

    /** @param {DraftSnapshot} draft */
    async #persist(draft, keepalive = false) {
        if (this.#conflicted) throw new Error('Draft changed elsewhere; copy your local text before reloading');
        const response = await window.fetch(this.#url, {
            method: 'POST',
            headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
            body: this.#body(draft),
            keepalive,
        });
        if (response.status === 409) {
            this.#conflicted = true;
        }
        if (!response.ok) throw new Error('Draft save failed');
        const result = await readDraftReceipt(response);
        this.savedRevision(draft.chatId, result.draft_revision);
    }
}
