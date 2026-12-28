import {
    byId,
    chatFragmentUrl,
    localizeMessageUpdatedTimes,
    parseFragment,
    rememberChat,
    syncElementAttributes,
} from './dom.js';
import { addCsrfToken, liveFormBody, preservePasswordVisibility, randomIdentifier, synchronizeLiveFormProgress } from './forms.js';
import { synchronizeBackendControls, synchronizeMemoryActions } from './backends.js';
import { synchronizeModelPickers } from './model-picker.js';
import { COMPOSER_MENU_SELECTOR } from './composer.js';
import { imageForm, imageWorkflow, prepareWorkflowControls, restoreImageWorkflow, showWorkflowControls } from './workflows.js';

const FULL_REFRESH = 'full';
const COMPOSER_REFRESH = 'composer';
const LIVE_REFRESH = 'live';
const STREAM_REFRESH_DELAY_MS = 75;
const LATEST_MESSAGE_ACTION_PATTERN = /^\/messages\/[^/]+\/(?:continue|regenerate|resend)$/;
const submissionKey = (chatId) => `jouzetsu-submission-${chatId}`;

const messageChildren = (messages) => Array.from(messages.children).filter(
    (child) => child instanceof HTMLElement && child.dataset.messageId && !child.classList.contains('is-removing'),
);

const skipRemovingMessages = (element) => {
    while (element?.classList.contains('is-removing')) element = element.nextElementSibling;
    return element;
};

/** @param {HTMLElement} current @param {HTMLElement} next */
const retainImageMessageState = (current, next) => {
    if (current.querySelector('.jouzetsu-image-prompt[open]')) {
        next.querySelector('.jouzetsu-image-prompt')?.setAttribute('open', '');
    }
    // The browser reveals a frame after decoding. Preserve it across unrelated full refreshes.
    const incoming = next.querySelector('[data-image-preview][src]');
    if (!(incoming instanceof HTMLImageElement)) return;
    const preview = current.querySelector('[data-image-preview]');
    if (preview instanceof HTMLImageElement && preview.getAttribute('src') === incoming.getAttribute('src')) {
        incoming.hidden = preview.hidden;
    }
};

const stableMarkup = (element) => {
    const clone = element.cloneNode(true);
    if (!(clone instanceof HTMLElement)) return '';
    [clone, ...clone.querySelectorAll('[style]')].forEach((item) => item.removeAttribute('style'));
    clone.classList.remove('is-resized');
    clone.removeAttribute('data-composer-requested-height');
    clone.removeAttribute('data-composer-minimum-height');
    return clone.outerHTML;
};

// Most siblings are unchanged during draft refreshes. Avoid cloning their entire subtrees.
const matchesComposerMarkup = (current, next) => {
    // Readiness and submission progress belong to the browser for the lifetime of each target.
    if (current.matches('.jouzetsu-composer-memory-actions')) return next.matches('.jouzetsu-composer-memory-actions');
    if (current.matches('form[data-live-context]')) {
        return current.id === next.id && current.dataset.liveContext === next.dataset.liveContext;
    }
    return current.isEqualNode(next) || stableMarkup(current) === stableMarkup(next);
};

const COMPOSER_INPUT_PATH = ['.jouzetsu-composer-form', '.jouzetsu-composer-input-row', '.jouzetsu-message-input'];
const IMAGE_PICKER_PATH = ['.jouzetsu-composer-menu-options', '[data-image-upload-control]', 'input[type="file"]'];

const syncRevisions = (current, next) => {
    for (const name of ['revision', 'draft_revision']) {
        const selector = `input[name="${name}"]`;
        const value = next.querySelector(selector)?.value;
        if (value === undefined) continue;
        for (const input of current.querySelectorAll(selector)) {
            if (input.value !== value) input.value = value;
        }
    }
};

const syncMemoryActions = (actions, next) => {
    // Retain focus, pending requests and feedback for each unchanged server.
    if (!actions.childElementCount && !next.childElementCount) return;
    const fingerprint = (group) => group.querySelector('[name="backend_fingerprint"]').value;
    const incoming = new Map(Array.from(next.children, group => [fingerprint(group), group]));
    for (const group of Array.from(actions.children)) {
        if (!incoming.delete(fingerprint(group))) group.remove();
    }
    for (const group of incoming.values()) actions.append(group);
};

const syncImageDialog = (dialog, next, dirty) => {
    // Another client can start a job or remove the selected workflow while the prompt is being typed.
    const select = dialog.querySelector('select[name="workflow"]');
    const choices = next?.querySelector('select[name="workflow"]');
    const generate = dialog.querySelector('[data-generate-image]');
    generate.disabled = next?.querySelector('[data-generate-image]').disabled ?? true;
    const actions = dialog.querySelector('[data-memory-actions]');
    actions.hidden = !choices;
    if (!choices) {
        actions.replaceChildren();
        return;
    }
    syncRevisions(dialog, next);
    const revision = Number(dialog.dataset.imageDraftRevision);
    const incoming = Number(next.dataset.imageDraftRevision);
    if (incoming < revision) return;
    const newer = !dirty && incoming > revision;
    const controls = dialog.querySelector('[data-workflow-controls]');
    const updated = next.querySelector('[data-workflow-controls]');
    const schemaChanged = controls.dataset.workflowSchema !== updated.dataset.workflowSchema;
    dialog.toggleAttribute('data-workflow-refresh-pending', schemaChanged && dirty);
    if (schemaChanged && dirty) {
        // Keep the submitted workflow and its controls together until the pending draft is saved.
        generate.disabled = true;
        return;
    }
    if (newer) {
        dialog.dataset.imageDraftRevision = next.dataset.imageDraftRevision;
        const prompt = dialog.querySelector('textarea');
        const value = next.querySelector('textarea').value;
        if (prompt.value !== value) prompt.value = value;
    }
    const choicesChanged = !select.isEqualNode(choices);
    if (newer || choicesChanged) {
        const selected = imageWorkflow(newer ? choices : select);
        if (choicesChanged) select.replaceChildren(...choices.options);
        restoreImageWorkflow(select, selected);
    }
    syncMemoryActions(actions, next.querySelector('[data-memory-actions]'));
    if (newer || schemaChanged) {
        prepareWorkflowControls(updated);
        controls.replaceWith(updated);
    } else if (!dirty) {
        // Local saves only persist the active variant. Keep edits to its counterpart while updating the gallery.
        const source = controls.querySelector('select[name="source_id"]');
        const images = updated.querySelector('select[name="source_id"]');
        if (source && images && !source.isEqualNode(images)) {
            const selected = source.value;
            source.replaceChildren(...images.options);
            source.value = selected;
            if (source.selectedIndex < 0) source.value = '';
        }
    }
    showWorkflowControls(dialog);
};

const reconcileComposerMarkup = (current, next, composer, imageDraftDirty, retainedPath = COMPOSER_INPUT_PATH) => {
    const branches = [[current, next]];
    for (const selector of retainedPath) {
        const [parent, nextParent] = branches.at(-1);
        const child = parent.querySelector(`:scope > ${selector}`);
        const nextChild = nextParent.querySelector(`:scope > ${selector}`);
        if (!child || !nextChild) return false;
        branches.push([child, nextChild]);
    }
    // Keep native input sessions connected: Android's IME and open file pickers depend on their DOM ancestry.
    for (let index = 0; index < branches.length; index += 1) {
        const [parent, nextParent] = branches[index];
        const saving = parent.dataset.chatMutationSaving === 'true';
        // The outer composer's attributes belong to viewport sizing and manual resizing.
        if (index > 0 || !parent.matches('.jouzetsu-composer')) syncElementAttributes(parent, nextParent);
        if (saving) {
            parent.dataset.chatMutationSaving = 'true';
            parent.setAttribute('aria-busy', 'true');
        }
        if (index === branches.length - 1) break;
        const [kept, nextKept] = branches[index + 1];
        let existing = parent.firstElementChild;
        for (const child of Array.from(nextParent.children)) {
            if (existing instanceof HTMLDialogElement && existing.hasAttribute('data-image-dialog')
                && (existing.open || imageDraftDirty || existing.querySelector('form[data-live-saving]')
                    || Number(existing.dataset.imageDraftRevision) > Number(child.dataset.imageDraftRevision))) {
                const replacement = existing.id === child.id ? child : null;
                syncImageDialog(existing, replacement, imageDraftDirty);
                existing = existing.nextElementSibling;
                if (replacement) continue;
            }
            if (child === nextKept) {
                while (existing && existing !== kept) {
                    const following = existing.nextElementSibling;
                    existing.remove();
                    existing = following;
                }
                existing = kept.nextElementSibling;
            } else if (!existing || existing === kept) parent.insertBefore(child, existing);
            else {
                const following = existing.nextElementSibling;
                if (!matchesComposerMarkup(existing, child)) {
                    const retainedMenu = existing.matches('[data-composer-menu]')
                        && child.matches('[data-composer-menu]')
                        && reconcileComposerMarkup(existing, child, composer, imageDraftDirty, IMAGE_PICKER_PATH);
                    const retainedReasoning = existing.matches('[data-generation-reasoning]')
                        && child.matches('[data-generation-reasoning]')
                        && composer.syncGenerationReasoning(existing, child);
                    if (!retainedMenu && !retainedReasoning) existing.replaceWith(child);
                }
                existing = following;
            }
        }
        while (existing) {
            const following = existing.nextElementSibling;
            existing.remove();
            existing = following;
        }
    }
    return true;
};

const formKey = (form) => form.id || `${new URL(form.getAttribute('action') || location.href, location.origin).href}|${form.elements.namedItem('chat_id')?.value || ''}|${form.elements.namedItem('model_id')?.value || ''}`;

const discardDependentEdits = (form) => {
    if (!form.dataset.liveDiscardEdits) return;
    const root = byId(form.dataset.liveDiscardEdits);
    if (root instanceof HTMLFormElement) delete root.dataset.localDirty;
    root?.querySelectorAll('form[data-local-dirty]').forEach((discarded) => { delete discarded.dataset.localDirty; });
};

const reconcileSurface = (current, next) => {
    preservePasswordVisibility(current, next);
    const focus = current.contains(document.activeElement) ? document.activeElement : null;
    const focusName = focus?.name;
    const focusForm = focus?.form instanceof HTMLFormElement ? formKey(focus.form) : '';
    const selection = typeof focus?.selectionStart === 'number' ? [focus.selectionStart, focus.selectionEnd] : null;
    const preserved = [];
    const localForms = current.querySelectorAll('form[data-local-dirty], form[data-live-saving="true"]:not([data-live-committed])');
    if (localForms.length) {
        const nextForms = new Map(Array.from(next.querySelectorAll('form'), form => [formKey(form), form]));
        for (const form of localForms) {
            const target = nextForms.get(formKey(form));
            if (!target) {
                if (form.hasAttribute('data-local-dirty') && !form.hasAttribute('data-live-context')) return false;
                continue;
            }
            if (form.dataset.liveContext !== target.dataset.liveContext) continue;
            preserved.push([target, form]);
        }
    }
    for (const queue of current.querySelectorAll('[data-queue-url][open]')) {
        const target = next.querySelector(`#${CSS.escape(queue.id)}`);
        if (target && target.dataset.liveContext === queue.dataset.liveContext) preserved.push([target, queue]);
    }
    preserved.forEach(([target, element]) => target.replaceWith(element));
    const restoreModelPickers = synchronizeModelPickers(current, next);
    current.replaceWith(next);
    const restored = focus?.isConnected ? focus
        : (focus?.id ? next.querySelector(`#${CSS.escape(focus.id)}`) : null)
            || Array.from(next.querySelectorAll('form')).find((form) => formKey(form) === focusForm)?.elements.namedItem(focusName);
    if (restored instanceof HTMLElement) {
        restored.focus({preventScroll: true});
        if (selection && typeof restored.setSelectionRange === 'function') restored.setSelectionRange(...selection);
    }
    restoreModelPickers();
    return restored instanceof HTMLElement ? restored : true;
};

export class ChatController {
    #composer;
    #messages;
    #drafts;
    #imageDrafts;
    #notices;
    #panels;
    #images;
    #refreshTimer = 0;
    #refreshInFlight = false;
    #scheduledRefreshKind = '';
    #queuedRefreshKind = '';
    #latestFullRefreshRequest = 0;
    #panelRefreshesInFlight = new Set();
    #queuedPanelRefreshes = new Set();
    #submissions = new Map();
    /** @type {Promise<void> | null} */
    #settingsRefresh = null;
    /** @type {Promise<void> | null} */
    #queuedSettingsRefresh = null;
    #settingsInvalidation = 0;

    constructor({ composer, messages, drafts, imageDrafts, notices, panels, images }) {
        this.#composer = composer;
        this.#messages = messages;
        this.#drafts = drafts;
        this.#imageDrafts = imageDrafts;
        this.#notices = notices;
        this.#panels = panels;
        this.#images = images;
    }

    #handleDeletedChat(current, requestId) {
        if (!current.isConnected || requestId !== this.#latestFullRefreshRequest) return;
        const dialog = current.querySelector('[data-image-dialog][open]');
        const form = imageForm(dialog);
        if (form?.elements.namedItem('prompt')?.value) {
            dialog.querySelector('[data-generate-image]').disabled = true;
            dialog.querySelector('[data-memory-actions]').hidden = true;
            this.#notices.announceForForm(form, 'This chat was deleted. Copy your image prompt before leaving.', true);
        } else if (this.#drafts.isDirty || current.querySelector('[data-composer-mode=edit]')) {
            this.#notices.announce('This chat was deleted. Copy your local text before leaving.', true);
        } else {
            window.location.assign('/chats');
        }
    }

    async replaceFragment() {
        const current = byId('chat-fragment');
        if (!(current instanceof HTMLElement)) return;
        this.#messages.closeContextMenu();
        const refreshRequest = this.#latestFullRefreshRequest + 1;
        this.#latestFullRefreshRequest = refreshRequest;
        try {
            const response = await window.fetch(chatFragmentUrl('/fragments/chat'), {
                headers: { 'HX-Request': 'true' },
                cache: 'no-store',
            });
            if (!response.ok) {
                if (response.status === 403) window.location.reload();
                if (response.status === 404) this.#handleDeletedChat(current, refreshRequest);
                return;
            }
            const markup = await response.text();
            if (refreshRequest !== this.#latestFullRefreshRequest) return;
            const next = parseFragment(markup, 'chat-fragment');
            if (!next) return;
            if (document.documentElement.classList.contains('jouzetsu-panel-open')) {
                next.setAttribute('inert', '');
                next.setAttribute('aria-hidden', 'true');
            }
            if (!current.isConnected) return;
            localizeMessageUpdatedTimes(next);
            this.#reconcileFragment(current, next);
            rememberChat();
            this.#images.synchronize();
            this.#messages.refreshOpenDialogs();
        } catch {
            // Keep the working page in place through a temporary reconnect.
        }
    }

    async replacePanelFragment(name) {
        if (this.#panelRefreshesInFlight.has(name)) {
            this.#queuedPanelRefreshes.add(name);
            return;
        }
        const current = byId(`${name}-panel`);
        if (!(current instanceof HTMLElement)) return;
        this.#panelRefreshesInFlight.add(name);
        const path = window.location.pathname;
        try {
            const response = await window.fetch(chatFragmentUrl(`/fragments/${encodeURIComponent(name)}`), {
                headers: { 'HX-Request': 'true' },
                cache: 'no-store',
            });
            if (!response.ok) return;
            const next = parseFragment(await response.text(), `${name}-panel`);
            if (!next || !current.isConnected || path !== window.location.pathname) return;
            if (current.classList.contains('is-open')) { next.classList.add('is-open'); next.removeAttribute('inert'); next.setAttribute('aria-hidden', 'false'); }
            if (current.dataset.chatId !== next.dataset.chatId) current.replaceWith(next);
            else if (current.outerHTML !== next.outerHTML) reconcileSurface(current, next);
        } catch {
            // Auxiliary panels should never take down chat interaction.
        } finally {
            this.#panelRefreshesInFlight.delete(name);
            const queued = this.#queuedPanelRefreshes.delete(name);
            if (queued || path !== window.location.pathname) void this.replacePanelFragment(name);
        }
    }

    refreshPanels() {
        return Promise.all([this.replacePanelFragment('navigation'), this.replacePanelFragment('settings')]);
    }

    /** @param {boolean} invalidatePending Whether older snapshots predate a configuration change. */
    refreshSettings(invalidatePending = false) {
        const current = document.querySelector('[data-utility-page]');
        if (!(current instanceof HTMLElement)) return Promise.resolve();
        if (invalidatePending) this.#settingsInvalidation += 1;
        if (this.#settingsRefresh) {
            // Await the requested snapshot without waiting indefinitely for later progress events.
            this.#queuedSettingsRefresh ??= this.#settingsRefresh.then(() => {
                this.#queuedSettingsRefresh = null;
                return this.refreshSettings();
            });
            return this.#queuedSettingsRefresh;
        }
        this.#settingsRefresh = this.#refreshSettings(current.id, current.dataset.utilityPage)
            .finally(() => { this.#settingsRefresh = null; });
        return this.#settingsRefresh;
    }

    refreshBackends(invalidatePending = false) {
        return byId('backends-settings') ? this.refreshSettings(invalidatePending) : Promise.resolve();
    }

    async #refreshSettings(id, fragment) {
        let current = byId(id);
        if (!(current instanceof HTMLElement)) return;
        const invalidation = this.#settingsInvalidation;
        const tab = current.querySelector('[role="tab"][aria-selected="true"]')?.dataset.tabName || '';
        try {
            const response = await fetch(`/fragments/${fragment}?tab=${encodeURIComponent(tab)}`, {
                headers: {'HX-Request': 'true'}, cache: 'no-store',
            });
            const markup = await response.text();
            if (!response.ok || invalidation !== this.#settingsInvalidation) return;
            current = byId(id);
            if (!(current instanceof HTMLElement)) return;
            const next = parseFragment(markup, id);
            if (!next) return;
            const selectedTabs = Array.from(current.querySelectorAll('[role="tab"][aria-selected="true"]'), tab => tab.id);
            const openChildren = Array.from(current.querySelectorAll('dialog[open]'), (dialog) => dialog.id);
            const scrollable = current.querySelectorAll('dialog, [data-tab-list], .jouzetsu-log-output, .jouzetsu-queue-jobs');
            const scrollPositions = new Map([byId('utility-main'), current, ...scrollable].filter(element => element?.id).map(
                (element) => [element.id, [element.scrollLeft, element.scrollTop]],
            ));
            const detailKey = (details, index) => details.id || details.dataset.testid || String(index);
            const expanded = new Map(Array.from(current.querySelectorAll('details')).map((details, index) => [detailKey(details, index), details.open]));
            next.querySelectorAll('dialog').forEach((dialog) => dialog.removeAttribute('open'));
            next.querySelectorAll('details').forEach((details, index) => { details.open = expanded.get(detailKey(details, index)) || false; });
            this.#notices.preserveSurfaceFeedback(current, next);
            const reconciled = reconcileSurface(current, next);
            if (!reconciled) return;
            synchronizeBackendControls(next);
            synchronizeLiveFormProgress();
            for (const tabId of selectedTabs) {
                const tab = next.querySelector(`#${CSS.escape(tabId)}`);
                if (tab) this.#panels.activateTab(tab, false, false);
            }
            this.#panels.synchronizeUtilityTabUrl();
            if (openChildren.length) {
                const focusTarget = reconciled instanceof HTMLElement ? reconciled : null;
                const hadAutofocus = focusTarget?.hasAttribute('autofocus');
                if (focusTarget) focusTarget.setAttribute('autofocus', '');
                for (const childId of openChildren) {
                    const child = byId(childId);
                    if (child instanceof HTMLDialogElement) child.showModal();
                }
                if (focusTarget && !hadAutofocus) focusTarget.removeAttribute('autofocus');
            }
            for (const [elementId, [scrollLeft, scrollTop]] of scrollPositions) {
                const element = byId(elementId);
                if (element) { element.scrollLeft = scrollLeft; element.scrollTop = scrollTop; }
            }
            if (reconciled instanceof HTMLElement) reconciled.focus({preventScroll: true});
        } catch { /* Reconnection will refresh settings from the shared configuration. */ }
    }

    async submitMutation(form, submitter = null) {
        const sendOnly = form.dataset.sendOnly === 'true';
        delete form.dataset.sendOnly;
        if (form.dataset.chatMutationSaving === 'true') return;
        const target = form.action;
        const action = new URL(target, window.location.origin).pathname;
        const generateImage = action === '/chat/generate-image';
        const followLatest = action === '/chat/send'
            || (action === '/messages/edit' && form.dataset.editingRole === 'user')
            || generateImage || LATEST_MESSAGE_ACTION_PATTERN.test(action);
        const flushDraft = !generateImage && !action.endsWith('/regenerate-image') && action !== '/chat/stop';
        const openedPanel = form.closest('.jouzetsu-panel.is-open');
        const sourcePath = window.location.pathname;
        const submitted = liveFormBody(form, submitter);
        // A shared dialog can reopen on another item before this request finishes.
        const dialog = form.closest('dialog');
        let closed = false;
        const onClose = () => { closed = true; };
        const reportError = (message) => {
            if (closed) this.#notices.announce(message, true);
            else this.#notices.announceForForm(form, message, true);
        };
        dialog?.addEventListener('close', onClose, { once: true });
        this.#notices.clearForForm(form);
        form.dataset.chatMutationSaving = 'true';
        form.setAttribute('aria-busy', 'true');
        try {
            const leavesChat = action === '/chats/new' || action.endsWith('/fork');
            if ((generateImage || leavesChat) && !await this.#imageDrafts.preserve()) return;
            if (flushDraft && this.#images.isUploading && !await this.#images.flush()) return;
            const previousSubmission = action === '/chat/send'
                ? this.#submission(submissionKey(submitted.get('chat_id'))) : null;
            const retry = previousSubmission
                && previousSubmission.content === submitted.get('content')
                && previousSubmission.images === submitted.get('images');
            // An unacknowledged send may already have cleared the shared draft.
            // Retry its receipt before attempting another mutation of that draft.
            if (flushDraft && !retry && this.#drafts.isDirty && !await this.#drafts.flush()) return;
            addCsrfToken(form);
            // Saving the draft can overlap a newer edit from another device.
            const body = generateImage ? submitted : liveFormBody(form, submitter);
            if (action === '/chat/send' || action === '/messages/edit') body.set('content', submitted.get('content') || '');
            body.set('revision', submitted.get('revision') || '');
            if (action === '/chat/send') {
                const key = submissionKey(body.get('chat_id'));
                const content = body.get('content');
                const images = body.get('images');
                let attempt = this.#submission(key);
                if (!attempt || attempt.content !== content || attempt.images !== images) attempt = {id: randomIdentifier(), content, images};
                this.#submissions.set(key, attempt);
                try { sessionStorage.setItem(key, JSON.stringify(attempt)); } catch { /* The in-memory attempt still protects retries. */ }
                body.set('submission_id', attempt.id);
                if (sendOnly) body.set('generate', 'false');
            }
            const persist = async () => {
                const response = await window.fetch(target, {
                    method: form.method || 'POST',
                    headers: { 'Content-Type': 'application/x-www-form-urlencoded', 'HX-Request': 'true' },
                    body,
                    cache: 'no-store',
                });
                if (response.ok && response.headers.get('X-Jouzetsu-Draft-Cleared') === 'true') {
                    this.#drafts.savedRevision(body.get('chat_id'), Number(response.headers.get('X-Jouzetsu-Draft-Revision')));
                }
                return response;
            };
            const response = action === '/chat/send' ? await this.#drafts.serialize(persist) : await persist();
            if (response.status === 403) {
                window.location.reload();
                return;
            }
            if (!response.ok) {
                reportError(await response.text());
                return;
            }
            const resultUrl = new URL(response.headers.get("X-Jouzetsu-Location") || response.url, window.location.origin);
            const error = resultUrl.searchParams.get('error');
            if (error) {
                reportError(error);
                return;
            }
            if (action === '/messages/edit' && sourcePath === window.location.pathname) this.#exitEditMode();
            if (action === '/chat/send') {
                const key = submissionKey(body.get('chat_id'));
                if (this.#submissions.get(key)?.id === body.get('submission_id')) {
                    this.#submissions.delete(key);
                    try { sessionStorage.removeItem(key); } catch { /* Browser storage is optional. */ }
                }
                const input = document.querySelector(`.jouzetsu-composer-form[data-chat-id="${body.get('chat_id')}"][data-composer-mode="compose"] .jouzetsu-message-input`);
                if (input instanceof HTMLTextAreaElement && input.value === body.get('content')) { input.value = ''; this.#drafts.markClean(); }
            }
            if (action === '/messages/edit' && sourcePath === window.location.pathname) this.#drafts.markClean();
            if (sourcePath === window.location.pathname && resultUrl.pathname !== sourcePath && (resultUrl.pathname === '/chats' || /^\/chats\/[A-Za-z0-9]+$/.test(resultUrl.pathname))) {
                window.location.assign(resultUrl.href);
                return;
            }
            if (openedPanel instanceof HTMLElement && sourcePath === window.location.pathname) {
                this.#panels.close({ restoreFocus: false, refresh: false });
            }
            if (!closed && dialog?.dataset.keepOpenOnSuccess !== 'true') dialog?.close();
            // Either this refresh or an overlapping SSE refresh can render the submitted change first.
            if (followLatest && sourcePath === window.location.pathname) this.#messages.resumeFollowing();
            await Promise.all([this.replaceFragment(), this.refreshPanels()]);
            const notice = resultUrl.searchParams.get('notice');
            if (notice && !closed && dialog?.open) this.#notices.announceForForm(form, notice);
            else if (notice) this.#notices.announce(notice);
        } catch {
            reportError('Could not save this change');
        } finally {
            dialog?.removeEventListener('close', onClose);
            delete form.dataset.chatMutationSaving;
            form.removeAttribute('aria-busy');
        }
    }

    async submitLiveForm(form, submitter = null) {
        const action = submitter?.hasAttribute('formaction') ? submitter.formAction : form.action;
        if (form.dataset.liveSaving === 'true') {
            if (submitter?.hasAttribute('formaction') && action !== form.dataset.liveAction) {
                form.dataset.livePendingAction = action;
            }
            return;
        }
        addCsrfToken(form);
        const backendFingerprint = form.elements.namedItem('backend_fingerprint')?.value;
        form.dataset.liveSaving = 'true';
        form.dataset.liveAction = action;
        form.setAttribute('aria-busy', 'true');
        const submitted = liveFormBody(form, submitter).toString();
        this.#notices.clearForForm(form);
        if (submitter?.dataset.busyLabel) form.dataset.liveBusyLabel = submitter.dataset.busyLabel;
        synchronizeLiveFormProgress();
        let resubmit = false;
        let accepted = false;
        try {
            const method = submitter?.hasAttribute('formmethod')
                ? submitter.formMethod
                : form.method || 'POST';
            const response = await window.fetch(action, {
                method,
                headers: { 'Content-Type': 'application/x-www-form-urlencoded', 'HX-Request': 'true' },
                body: submitted,
                cache: 'no-store',
            });
            if (response.status === 403) {
                window.location.reload();
                return;
            }
            if (!response.ok) {
                this.#notices.announceForForm(form, await response.text(), true);
                if (form.dataset.liveRefreshOnError === 'true') await this.refreshSettings(true);
                return;
            }
            const resultUrl = new URL(response.headers.get("X-Jouzetsu-Location") || response.url, window.location.origin);
            const error = resultUrl.searchParams.get('error');
            if (error) {
                this.#notices.announceForForm(form, error, true);
                return;
            }
            accepted = true;
            const revision = response.headers.get('X-Jouzetsu-Chat-Revision');
            resubmit = liveFormBody(form, submitter).toString() !== submitted;
            const acknowledgedBackend = response.headers.get('X-Jouzetsu-Backend-Fingerprint');
            if (acknowledgedBackend && backendFingerprint) {
                // Other backend forms may still contain defaults superseded by this action.
                // Model editors write independent fields and can safely keep their edits.
                document.querySelectorAll('input[name="backend_fingerprint"]').forEach((input) => {
                    if (input.value === backendFingerprint && (input.form === form || input.form?.hasAttribute('data-backend-model-settings'))) {
                        input.value = acknowledgedBackend;
                        input.defaultValue = acknowledgedBackend;
                    }
                });
            }
            if (revision && form.elements.namedItem('revision')) form.elements.namedItem('revision').value = revision;
            discardDependentEdits(form);
            if (!resubmit) delete form.dataset.localDirty;
            // Refresh accepted values while keeping duplicate submissions blocked.
            form.dataset.liveCommitted = 'true';
            if (form.dataset.liveBackendsOnly !== 'true') {
                await Promise.all([this.replaceFragment(), this.refreshPanels()]);
            }
            if (new URL(form.action).pathname.startsWith('/settings/backends/')) await this.refreshBackends(true);
            if (!resubmit && form.dataset.liveCloseDialog) this.#panels.closeDialog(byId(form.dataset.liveCloseDialog));
            this.#notices.announceForForm(
                form,
                submitter?.dataset.liveNotice || form.dataset.liveNotice || resultUrl.searchParams.get('notice') || 'Saved',
            );
        } catch {
            this.#notices.announceForForm(form, 'Could not complete this action. Please try again.', true);
        } finally {
            delete form.dataset.liveSaving;
            delete form.dataset.liveAction;
            delete form.dataset.liveCommitted;
            delete form.dataset.liveBusyLabel;
            form.removeAttribute('aria-busy');
            synchronizeLiveFormProgress();
            const pendingAction = form.dataset.livePendingAction;
            delete form.dataset.livePendingAction;
            if (accepted && pendingAction) {
                const current = Array.from(document.forms).find((candidate) => formKey(candidate) === formKey(form));
                const pendingButton = Array.from(current?.querySelectorAll('button[formaction]') || []).find(
                    (button) => button.formAction === pendingAction,
                );
                if (pendingButton && !pendingButton.disabled) current.requestSubmit(pendingButton);
            } else if (resubmit && form.isConnected && form.querySelector('[data-live-autosave]')) form.requestSubmit();
        }
    }

    #submission(key) {
        const current = this.#submissions.get(key);
        if (current) return current;
        try {
            const attempt = JSON.parse(sessionStorage.getItem(key));
            return attempt && typeof attempt.id === 'string'
                && typeof attempt.content === 'string' && typeof attempt.images === 'string'
                ? attempt : null;
        }
        catch { return null; }
    }

    async navigate(href) {
        const url = new URL(href, window.location.origin);
        if (url.origin !== window.location.origin || !(url.pathname === '/' || /^\/chats\/[A-Za-z0-9]+$/.test(url.pathname))) return;
        if (!await this.#preserveChatChanges()) return;
        if (url.pathname === '/' && this.#images.hasFailedAttachments) {
            this.#panels.close({ refresh: false });
            this.#notices.announce('Retry or discard unsaved attachments in their original chat before leaving.', true);
            return;
        }
        if (url.pathname === '/') {
            window.location.assign(url.href);
            return;
        }
        this.#panels.close({ refresh: false });
        const currentUrl = new URL(window.location.href);
        this.#setHistoryUrl(url, currentUrl.searchParams.has('edit') && !url.searchParams.has('edit'));
        await Promise.all([this.replaceFragment(), this.refreshPanels()]);
    }

    async handlePopstate() {
        const settings = document.querySelector('[data-utility-page]');
        if (settings instanceof HTMLElement) {
            const name = new URL(location.href).searchParams.get('tab');
            const tab = settings.querySelector(`[role="tab"][data-tab-name="${CSS.escape(name || '')}"]`)
                || settings.querySelector('[role="tab"]');
            if (tab) this.#panels.activateTab(tab, false, false);
            this.#panels.synchronizeUtilityTabUrl();
            return;
        }
        if (!/^\/chats\/[A-Za-z0-9]+$/.test(window.location.pathname)) return;
        if (!await this.#preserveChatChanges()) {
            const id = byId('chat-fragment')?.dataset.chatId;
            if (id) history.replaceState({}, '', `/chats/${id}`);
            return;
        }
        await Promise.all([this.replaceFragment(), this.refreshPanels()]);
    }

    async #preserveChatChanges() {
        // Edits and attachments can arrive while an earlier save is awaiting acknowledgment.
        do {
            if (this.#images.isUploading && !await this.#images.flush()) return false;
            if (!await this.#drafts.preserve()) return false;
            if (!await this.#imageDrafts.preserve()) return false;
        } while (this.#images.isUploading || this.#drafts.isDirty || this.#imageDrafts.isDirty);
        return true;
    }

    scheduleRefresh(kind) {
        if (this.#refreshInFlight) {
            this.#queuedRefreshKind = this.#preferredRefresh(this.#queuedRefreshKind, kind);
            return;
        }
        this.#scheduledRefreshKind = this.#preferredRefresh(this.#scheduledRefreshKind, kind);
        if (this.#refreshTimer) return;
        this.#refreshTimer = window.setTimeout(() => {
            this.#refreshTimer = 0;
            const scheduledKind = this.#scheduledRefreshKind;
            this.#scheduledRefreshKind = '';
            void this.#refresh(scheduledKind);
        }, STREAM_REFRESH_DELAY_MS);
    }

    scheduleFullRefresh() {
        this.scheduleRefresh(FULL_REFRESH);
    }

    scheduleLiveRefresh() {
        this.scheduleRefresh(LIVE_REFRESH);
    }

    scheduleComposerRefresh() {
        this.scheduleRefresh(COMPOSER_REFRESH);
    }

    #reconcileFragment(current, next) {
        const currentTopbar = current.querySelector(':scope > .jouzetsu-topbar');
        const nextTopbar = next.querySelector(':scope > .jouzetsu-topbar');
        const currentList = current.querySelector('.jouzetsu-messages');
        const nextList = next.querySelector('.jouzetsu-messages');
        const currentComposer = current.querySelector(':scope > .jouzetsu-composer');
        const nextComposer = next.querySelector(':scope > .jouzetsu-composer');
        if (
            !(currentTopbar instanceof HTMLElement)
            || !(nextTopbar instanceof HTMLElement)
            || !(currentList instanceof HTMLElement)
            || !(nextList instanceof HTMLElement)
            || !(currentComposer instanceof HTMLElement)
            || !(nextComposer instanceof HTMLElement)
        ) {
            current.replaceWith(next);
            this.#messages.watchScrollContainer();
            this.#messages.restoreScrollAfterNavigation();
            return;
        }
        const sameChat = current.dataset.chatId === next.dataset.chatId;
        if (!sameChat) this.#messages.saveScrollForNavigation();
        const anchor = sameChat ? this.#messages.captureStreamingMessageAnchor() : null;
        syncElementAttributes(current, next);
        if (currentTopbar.outerHTML !== nextTopbar.outerHTML) {
            const focusedPanel = currentTopbar.contains(document.activeElement) ? document.activeElement.dataset.panelOpen : '';
            currentTopbar.replaceWith(nextTopbar);
            if (focusedPanel) nextTopbar.querySelector(`[data-panel-open="${CSS.escape(focusedPanel)}"]`)?.focus({ preventScroll: true });
        }
        this.#reconcileMessageList(currentList, nextList, sameChat);
        this.#reconcileComposer(currentComposer, nextComposer, next.dataset.draftRevision);
        if (sameChat) this.#messages.reconcileScroll(anchor);
        else this.#messages.restoreScrollAfterNavigation();
    }

    #reconcileComposer(currentComposer, nextComposer, draftRevision) {
        const currentForm = currentComposer.querySelector('.jouzetsu-composer-form');
        const nextForm = nextComposer.querySelector('.jouzetsu-composer-form');
        const currentChatId = currentForm instanceof HTMLFormElement ? currentForm.dataset.chatId || '' : '';
        const nextChatId = nextForm instanceof HTMLFormElement ? nextForm.dataset.chatId || '' : '';
        const sameChat = Boolean(currentChatId && currentChatId === nextChatId);
        if (sameChat) {
            const refresh = () => this.scheduleComposerRefresh();
            this.#drafts.observeRevision(nextChatId, Number(draftRevision), refresh);
            const imageDialog = nextComposer.querySelector('[data-image-dialog]');
            if (imageDialog) this.#imageDrafts.observeRevision(nextChatId, Number(imageDialog.dataset.imageDraftRevision), refresh);
        }
        const sameComposerMode = (
            currentForm instanceof HTMLFormElement
            && nextForm instanceof HTMLFormElement
            && currentForm.dataset.composerMode === nextForm.dataset.composerMode
        );
        if (sameChat && sameComposerMode) {
            currentComposer.querySelectorAll(COMPOSER_MENU_SELECTOR).forEach((menu) => {
                const kind = menu.dataset.composerSubmenu;
                const selector = kind ? `[data-composer-submenu="${CSS.escape(kind)}"]` : '[data-composer-menu]';
                const nextMenu = nextComposer.querySelector(selector);
                if (menu instanceof HTMLDetailsElement && nextMenu instanceof HTMLDetailsElement) nextMenu.open = menu.open;
            });
        }
        const missingEditedMessage = sameChat
            && currentForm?.dataset.composerMode === 'edit'
            && nextForm?.dataset.composerMode !== 'edit'
            && new URL(location.href).searchParams.get('edit') === currentForm.elements.namedItem('message_id')?.value;
        const enteringEditMode = (
            currentForm instanceof HTMLFormElement
            && nextForm instanceof HTMLFormElement
            && currentForm.dataset.composerMode === 'compose'
            && nextForm.dataset.composerMode === 'edit'
        );
        const preserveComposerDraft = sameChat && (sameComposerMode || missingEditedMessage) && (
            this.#drafts.isDirty || this.#submissions.has(submissionKey(currentChatId))
            || currentForm?.dataset.composerMode === 'edit'
        );
        const currentInput = currentForm?.querySelector('.jouzetsu-message-input');
        const liveDraft = preserveComposerDraft && currentInput instanceof HTMLTextAreaElement ? {
            chatId: currentChatId, value: currentInput.value,
            revision: Number(currentForm.elements.namedItem('draft_revision')?.value || '0'),
            images: currentForm.elements.namedItem('images')?.value,
            hasImages: currentForm.dataset.hasImages,
        } : null;
        const preserveImages = liveDraft && Number(draftRevision) > liveDraft.revision;
        const imageUpload = preserveImages ? currentComposer.querySelector('[data-image-upload-form]') : null;
        const editRevision = currentForm?.dataset.composerMode === 'edit' ? currentForm.elements.namedItem('revision')?.value : null;
        const selection = sameChat && sameComposerMode ? this.#composer.focusedSelection() : null;
        let renderedComposer = currentComposer;
        if (!missingEditedMessage && !matchesComposerMarkup(currentComposer, nextComposer)) {
            const nextInput = nextForm?.querySelector('.jouzetsu-message-input');
            if (sameChat && sameComposerMode
                && currentInput instanceof HTMLTextAreaElement && nextInput instanceof HTMLTextAreaElement
                && reconcileComposerMarkup(currentComposer, nextComposer, this.#composer, this.#imageDrafts.isDirty)) {
                if (!liveDraft && currentInput.value !== nextInput.value) currentInput.value = nextInput.value;
            } else {
                currentComposer.replaceWith(nextComposer);
                renderedComposer = nextComposer;
            }
        }
        const renderedForm = renderedComposer.querySelector('.jouzetsu-composer-form');
        const renderedInput = renderedForm?.querySelector('.jouzetsu-message-input');
        if (
            liveDraft
            && renderedForm instanceof HTMLFormElement
            && renderedInput instanceof HTMLTextAreaElement
            && renderedForm.dataset.chatId === liveDraft.chatId
            && renderedInput.value !== liveDraft.value
        ) renderedInput.value = liveDraft.value;
        if (editRevision !== null && renderedForm instanceof HTMLFormElement && sameComposerMode) renderedForm.elements.namedItem('revision').value = editRevision;
        if (enteringEditMode) this.#composer.focusInput(renderedInput);
        else if (
            renderedForm instanceof HTMLFormElement
            && renderedInput instanceof HTMLTextAreaElement
            && renderedForm.dataset.chatId === currentChatId
        ) this.#composer.restoreSelection(renderedInput, selection);
        if (liveDraft && renderedForm instanceof HTMLFormElement) {
            const revision = renderedForm.elements.namedItem('draft_revision');
            if (revision instanceof HTMLInputElement) revision.value = String(liveDraft.revision);
            if (preserveImages) {
                const images = renderedForm.elements.namedItem('images');
                if (images instanceof HTMLInputElement) images.value = liveDraft.images;
                renderedForm.dataset.hasImages = liveDraft.hasImages;
                if (renderedInput instanceof HTMLTextAreaElement) renderedInput.required = liveDraft.hasImages !== 'true';
                const nextUpload = renderedComposer.querySelector('[data-image-upload-form]');
                if (imageUpload && nextUpload) nextUpload.replaceWith(imageUpload);
            }
        }
        if (missingEditedMessage) this.#notices.announce('This message was deleted. Your local edit is preserved; copy it before cancelling.', true);
        this.#composer.reconcileViewport();
        this.#composer.restoreHeight();
        this.#composer.autoSizeInput(renderedInput);
        this.#composer.syncPrimary();
        synchronizeMemoryActions();
        this.#composer.syncStatusElapsedTimer();
    }

    #reconcileMessageList(current, next, sameChat) {
        const animateRemovals = sameChat && !next.querySelector('.is-streaming');
        syncElementAttributes(current, next);
        const nextChildren = Array.from(next.children);
        const currentById = new Map(messageChildren(current).map((message) => [message.dataset.messageId, message]));
        const nextIds = new Set(nextChildren.map((message) => message.dataset.messageId));
        for (const message of currentById.values()) {
            if (nextIds.has(message.dataset.messageId)) continue;
            if (
                animateRemovals
                && message.matches('.is-user, .is-assistant')
                && !message.matches('.is-streaming, .is-regenerating')
            ) this.#messages.animateRemoval(message);
            else message.remove();
        }
        let insertionPoint = skipRemovingMessages(current.firstElementChild);
        for (const nextChild of nextChildren) {
            const existing = currentById.get(nextChild.dataset.messageId);
            let message = nextChild;
            if (existing) {
                // A new revision alone should not replace a message or reload its images.
                syncRevisions(existing, nextChild);
                if (sameChat && existing.dataset.generatedImage) retainImageMessageState(existing, nextChild);
                if (existing.isEqualNode(nextChild)) message = existing;
                else {
                    existing.replaceWith(nextChild);
                    if (insertionPoint === existing) insertionPoint = nextChild;
                }
            } else if (insertionPoint?.isEqualNode(nextChild)) message = insertionPoint;
            if (message !== insertionPoint) current.insertBefore(message, insertionPoint);
            insertionPoint = skipRemovingMessages(message.nextElementSibling);
        }
        while (insertionPoint) {
            const nextSibling = skipRemovingMessages(insertionPoint.nextElementSibling);
            insertionPoint.remove();
            insertionPoint = nextSibling;
        }
    }

    async replaceComposerFragment() {
        const current = byId('chat-fragment');
        if (!(current instanceof HTMLElement)) return;
        const fullRefresh = this.#latestFullRefreshRequest;
        try {
            const response = await fetch(chatFragmentUrl('/fragments/chat/composer'), {
                headers: {'HX-Request': 'true'}, cache: 'no-store',
            });
            if (!response.ok) {
                if (response.status === 403) window.location.reload();
                else if (response.status === 404) this.scheduleFullRefresh();
                return;
            }
            const next = parseFragment(await response.text(), 'chat-composer-fragment');
            if (!next || !current.isConnected || fullRefresh !== this.#latestFullRefreshRequest) return;
            if (current.dataset.chatId !== next.dataset.chatId || current.dataset.revision !== next.dataset.revision) {
                this.scheduleFullRefresh();
                return;
            }
            if (Number(next.dataset.draftRevision) < Number(current.dataset.draftRevision)) return;
            const composer = current.querySelector(':scope > .jouzetsu-composer');
            const nextComposer = next.querySelector(':scope > .jouzetsu-composer');
            if (!(composer instanceof HTMLElement) || !(nextComposer instanceof HTMLElement)) return;
            current.dataset.draftRevision = next.dataset.draftRevision;
            this.#reconcileComposer(composer, nextComposer, next.dataset.draftRevision);
            this.#images.synchronize();
        } catch { /* A later notification or reconnect refreshes the shared draft. */ }
    }

    async #replaceLiveFragment() {
        const current = byId('chat-fragment');
        if (!(current instanceof HTMLElement)) return;
        const fullRefreshAtRequestStart = this.#latestFullRefreshRequest;
        try {
            const response = await window.fetch(chatFragmentUrl('/fragments/chat/live'), {
                headers: { 'HX-Request': 'true' },
                cache: 'no-store',
            });
            if (!response.ok) {
                if (response.status === 403) window.location.reload();
                if (response.status === 404) this.#handleDeletedChat(current, fullRefreshAtRequestStart);
                return;
            }
            const markup = await response.text();
            if (fullRefreshAtRequestStart !== this.#latestFullRefreshRequest) return;
            const next = parseFragment(markup, 'chat-live-fragment');
            if (!next) return;
            const currentForm = current.querySelector('.jouzetsu-composer-form');
            if (
                !(currentForm instanceof HTMLFormElement)
                || currentForm.dataset.chatId !== next.dataset.chatId
                || current.dataset.revision !== next.dataset.revision
                || currentForm.dataset.composerGenerating !== next.dataset.generating
            ) {
                this.scheduleFullRefresh();
                return;
            }
            if (!this.#composer.syncLiveStatus(
                current.querySelector('[data-composer-status]'),
                next.querySelector('[data-live-composer-status]'),
            )) {
                this.scheduleFullRefresh();
                return;
            }
            if (!this.#composer.syncGenerationReasoning(
                current.querySelector('[data-generation-reasoning]'),
                next.querySelector('[data-live-generation-reasoning]'),
            )) {
                this.scheduleFullRefresh();
                return;
            }
            const { imageJobId, imagePreviewUrl } = next.dataset;
            if (imageJobId && !this.#images.syncPreview(imageJobId, imagePreviewUrl)) {
                this.scheduleFullRefresh();
                return;
            }
            const nextMessage = next.querySelector('[data-live-streaming-message-id]');
            if (nextMessage instanceof HTMLElement && !this.#messages.syncStreamingContent(nextMessage)) {
                this.scheduleFullRefresh();
            }
        } catch {
            // A full refresh on the next event safely heals transient failures.
        }
    }

    async #refresh(kind) {
        if (this.#refreshInFlight) {
            this.#queuedRefreshKind = this.#preferredRefresh(this.#queuedRefreshKind, kind);
            return;
        }
        this.#refreshInFlight = true;
        try {
            if (kind === FULL_REFRESH) await this.replaceFragment();
            else if (kind === COMPOSER_REFRESH) {
                await this.replaceComposerFragment();
                // A draft event can coalesce with tokens; update both without a transcript render.
                if (document.querySelector('.jouzetsu-composer-form')?.dataset.composerGenerating === 'true') await this.#replaceLiveFragment();
            }
            else await this.#replaceLiveFragment();
        } finally {
            this.#refreshInFlight = false;
            if (!this.#queuedRefreshKind) return;
            const queuedKind = this.#queuedRefreshKind;
            this.#queuedRefreshKind = '';
            this.scheduleRefresh(queuedKind);
        }
    }

    #preferredRefresh(currentKind, nextKind) {
        if (currentKind === FULL_REFRESH || nextKind === FULL_REFRESH) return FULL_REFRESH;
        if (currentKind === COMPOSER_REFRESH || nextKind === COMPOSER_REFRESH) return COMPOSER_REFRESH;
        return LIVE_REFRESH;
    }

    #setHistoryUrl(url, replace) {
        const destination = `${url.pathname}${url.search}${url.hash}`;
        if (replace) window.history.replaceState({}, '', destination);
        else window.history.pushState({}, '', destination);
    }

    #exitEditMode() {
        const url = new URL(window.location.href);
        if (!url.searchParams.has('edit')) return;
        url.searchParams.delete('edit');
        this.#setHistoryUrl(url, true);
    }

}
