import { CharacterEditorController } from './character-editor.js';
import {
    handleBackendControlChange,
    synchronizeBackendControls,
    synchronizeMemoryActions,
    watchBackendQueue,
} from './backends.js';
import { ChatController } from './chat.js';
import { COMPOSER_MENU_SELECTOR, ComposerController, currentComposerDraft } from './composer.js';
import { DeviceActivityController } from './device-activity.js';
import { DraftController } from './drafts.js';
import { byId, localizeMessageUpdatedTimes, rememberChat } from './dom.js';
import { addCsrfToken, randomIdentifier, togglePasswordVisibility } from './forms.js';
import { ImageController } from './images.js';
import { isJsonObject, isNonNegativeInteger } from './json.js';
import {
    ImageDraftController, handleWorkflowInput, prepareWorkflowControls, showWorkflowControls, updateSettingSummary,
} from './workflows.js';
import { MessageController } from './messages.js';
import { ModelPickerController } from './model-picker.js';
import { NoticeController, RETRY_DRAFT_NOTICE_ACTION, RETRY_IMAGE_DRAFT_NOTICE_ACTION } from './notices.js';
import { PanelController } from './panels.js';

const DRAFT_FLUSH_TIMEOUT_MS = 650;
const DEVICE_COOKIE_NAME = 'jouzetsu_device_id';
const DEVICE_ID_PATTERN = /^dvc_[A-Za-z0-9_-]{8,160}$/;
const EDITABLE_SURFACE_SELECTOR = '.jouzetsu-panel, dialog, [data-utility-page]';

const bootstrapDeviceCookie = () => {
    const bootstrap = document.querySelector('[data-device-cookie-bootstrap="true"]');
    if (!(bootstrap instanceof HTMLElement)) return;
    const maxAgeSeconds = Number(bootstrap.dataset.deviceCookieMaxAge || '0');
    if (!Number.isInteger(maxAgeSeconds) || maxAgeSeconds < 1) return;
    const readCookie = () => {
        const prefix = `${DEVICE_COOKIE_NAME}=`;
        const match = document.cookie.split(';').map((part) => part.trim()).find((part) => part.startsWith(prefix));
        return match ? decodeURIComponent(match.slice(prefix.length)) : '';
    };
    const createDeviceId = () => `dvc_${randomIdentifier()}`;
    let deviceId = '';
    try {
        deviceId = window.localStorage.getItem(DEVICE_COOKIE_NAME) || readCookie();
    } catch {
        deviceId = readCookie();
    }
    if (!DEVICE_ID_PATTERN.test(deviceId)) {
        deviceId = createDeviceId();
        try {
            window.localStorage.setItem(DEVICE_COOKIE_NAME, deviceId);
        } catch {
            // Cookie persistence remains available when local storage is blocked.
        }
    }
    if (readCookie() !== deviceId) {
        document.cookie = `${DEVICE_COOKIE_NAME}=${encodeURIComponent(deviceId)}; Path=/; SameSite=Lax; Max-Age=${maxAgeSeconds}`;
        window.setTimeout(() => window.location.reload(), 50);
    }
};

/** @param {Element | null} composer @param {PointerEvent} event @param {ComposerController} controller */
const installComposerResize = (composer, event, controller) => {
    if (!(composer instanceof HTMLElement)) return;
    const handle = event.target instanceof Element ? event.target.closest('.jouzetsu-composer-resize-handle') : null;
    if (!(handle instanceof HTMLElement)) return;
    const pointerId = event.pointerId;
    const startY = event.clientY;
    const startHeight = composer.getBoundingClientRect().height;
    /** @param {PointerEvent} moveEvent */
    const move = (moveEvent) => {
        if (moveEvent.pointerId === pointerId) controller.setHeight(composer, startHeight + startY - moveEvent.clientY);
    };
    /** @param {PointerEvent} finishEvent */
    const finish = (finishEvent) => {
        if (finishEvent.pointerId !== pointerId) return;
        handle.removeEventListener('pointermove', move);
        handle.removeEventListener('pointerup', finish);
        handle.removeEventListener('pointercancel', finish);
        if (handle.hasPointerCapture(pointerId)) handle.releasePointerCapture(pointerId);
    };
    event.preventDefault();
    handle.setPointerCapture(pointerId);
    handle.addEventListener('pointermove', move);
    handle.addEventListener('pointerup', finish);
    handle.addEventListener('pointercancel', finish);
};

/** @param {HTMLInputElement} target */
const colourOverrideContainer = target => target.closest('[data-colour-override]');

/** @param {Element | null} container */
const synchronizeColourOverride = (container) => {
    if (!(container instanceof HTMLElement)) return;
    const automatic = container.querySelector('[data-colour-override-automatic]');
    if (!(automatic instanceof HTMLInputElement)) return;
    container.classList.toggle('is-automatic', automatic.checked);
};

/** @param {HTMLInputElement} picker */
const activateColourOverride = (picker) => {
    const container = colourOverrideContainer(picker);
    if (!(container instanceof HTMLElement)) return;
    const automatic = container.querySelector('[data-colour-override-automatic]');
    if (automatic instanceof HTMLInputElement) automatic.checked = false;
    synchronizeColourOverride(container);
};

export const startApplication = () => {
    const notices = new NoticeController();
    /** @type {ComposerController} */
    const composer = new ComposerController({ isUploadingImages: () => images.isUploading });
    const characters = new CharacterEditorController();
    const messages = new MessageController();
    const drafts = new DraftController(currentComposerDraft, notices.announce.bind(notices));
    const imageDrafts = new ImageDraftController(notices, () => chat.scheduleComposerRefresh());
    const deviceActivity = new DeviceActivityController();
    const panels = new PanelController();
    const modelPickers = new ModelPickerController();
    const images = new ImageController({
        announce: notices.announce.bind(notices), syncPrimary: composer.syncPrimary.bind(composer), drafts,
        uploadSource: imageDrafts.uploadSource.bind(imageDrafts),
    });
    const chat = new ChatController({ composer, messages, drafts, imageDrafts, notices, panels, images });
    rememberChat();
    images.setRefresh(chat.replaceComposerFragment.bind(chat));
    panels.setRefreshPanel(chat.replacePanelFragment.bind(chat));
    messages.watchScrollContainer();

    document.addEventListener('click', (event) => {
        panels.handleBackdropClick(event);
        const target = event.target instanceof Element ? event.target : null;
        if (!target) return;
        composer.handleMenuClick(target);
        if (modelPickers.handleClick(target)) {
            event.preventDefault();
            return;
        }
        const passwordToggle = target.closest('[data-password-toggle]');
        if (passwordToggle instanceof HTMLButtonElement) {
            togglePasswordVisibility(passwordToggle);
            return;
        }
        if (images.handleClick(target)) {
            event.preventDefault();
            return;
        }
        const send = target.closest('[data-testid="send-message-button"]');
        if (send instanceof HTMLButtonElement && send.form) send.form.dataset.sendOnly = event.shiftKey ? 'true' : 'false';
        const tab = target.closest('[data-tab-target]');
        if (tab instanceof HTMLButtonElement) {
            event.preventDefault();
            panels.activateTab(tab);
            return;
        }
        if (characters.handleClick(target)) {
            event.preventDefault();
            return;
        }
        const noticeAction = target.closest('[data-notice-action]')?.getAttribute('data-notice-action');
        if (noticeAction === RETRY_DRAFT_NOTICE_ACTION || noticeAction === RETRY_IMAGE_DRAFT_NOTICE_ACTION) {
            event.preventDefault();
            notices.dismiss();
            const pending = noticeAction === RETRY_IMAGE_DRAFT_NOTICE_ACTION ? imageDrafts : drafts;
            void pending.flush();
            return;
        }
        if (noticeAction) return;
        if (target.closest('[data-notice-dismiss]')) {
            event.preventDefault();
            notices.dismiss();
            panels.removeTransientParameters();
            return;
        }
        const panelTarget = target.closest('[data-panel-open]');
        if (panelTarget instanceof HTMLElement) {
            panels.open(panelTarget.dataset.panelOpen || '', panelTarget);
            return;
        }
        if (target.closest('[data-panel-close]') || target.matches('[data-panel-backdrop]')) {
            panels.close();
            return;
        }
        const dialogTarget = target.closest('[data-dialog-open]');
        if (dialogTarget instanceof HTMLElement) {
            event.preventDefault();
            const dialog = byId(dialogTarget.dataset.dialogOpen || '');
            if (dialog instanceof HTMLDialogElement && !dialog.open) {
                panels.close({ restoreFocus: false, refresh: false });
                if (dialog.hasAttribute('data-image-dialog')) {
                    prepareWorkflowControls(dialog);
                    showWorkflowControls(dialog);
                }
                dialog.showModal();
            }
            return;
        }
        const dialogClose = target.closest('[data-dialog-close]');
        if (dialogClose instanceof HTMLElement) {
            const dialog = byId(dialogClose.dataset.dialogClose || '');
            if (dialog instanceof HTMLDialogElement) panels.closeDialog(dialog);
            return;
        }
        if (target.closest('[data-message-copy]')) {
            event.preventDefault();
            void messages.copySelectedMessage().then((copied) => {
                notices.announce(copied ? 'Message copied' : 'Could not copy message', !copied);
            });
            return;
        }
        if (target.closest('[data-message-details-open]')) {
            event.preventDefault();
            messages.openDetails();
            return;
        }
        const contextMenu = byId('message-context-menu');
        if (contextMenu instanceof HTMLElement && !contextMenu.contains(target)) messages.closeContextMenu();
        const suggestion = target.closest('[data-suggestion]');
        if (suggestion instanceof HTMLElement) {
            const input = document.querySelector('[data-draft-sync]');
            if (!(input instanceof HTMLTextAreaElement)) return;
            const separator = !input.value || /[\s]$/.test(input.value) ? '' : '\n';
            input.value = `${input.value}${separator}${suggestion.dataset.suggestion || ''}`;
            input.dispatchEvent(new Event('input', { bubbles: true }));
            input.focus();
            return;
        }
        const link = target.closest('a[href]');
        if (link instanceof HTMLAnchorElement && !event.defaultPrevented
            && event.button === 0 && !event.altKey && !event.ctrlKey && !event.metaKey && !event.shiftKey) {
            if (link.dataset.chatNavigation === 'true') {
                event.preventDefault();
                void chat.navigate(link.href);
                return;
            }
            if (messages.openImage(link)) {
                event.preventDefault();
                return;
            }
        }
        if (!event.defaultPrevented && link instanceof HTMLAnchorElement && link.closest('#chat-fragment')) {
            messages.saveScrollForNavigation();
        }
    });

    document.addEventListener('submit', (event) => {
        const form = event.target;
        if (!(form instanceof HTMLFormElement)) return;
        if (form.dataset.draftFlushed === 'true') return;
        const submitter = event.submitter;
        if (images.handleSubmit(form, submitter)) {
            event.preventDefault();
            return;
        }
        if (!characters.validateForm(form, submitter)) {
            event.preventDefault();
            return;
        }
        const confirmation = submitter?.dataset.confirm || form.dataset.confirm;
        if (confirmation && !window.confirm(confirmation)) {
            event.preventDefault();
            return;
        }
        addCsrfToken(form);
        characters.beginSubmit(form);
        const composerInput = form.querySelector('.jouzetsu-message-input');
        if (
            composerInput instanceof HTMLTextAreaElement
            && (form.action.endsWith('/chat/send') || form.action.endsWith('/messages/edit'))
        ) composer.resetHeight(composerInput.closest('.jouzetsu-composer'));
        if (form.dataset.liveSubmit === 'true') {
            event.preventDefault();
            void chat.submitLiveForm(
                form,
                submitter instanceof HTMLButtonElement ? submitter : null,
            );
            return;
        }
        if (form.dataset.chatMutation === 'true') {
            event.preventDefault();
            void chat.submitMutation(form, submitter);
            return;
        }
        messages.saveScrollForNavigation();
        const draft = currentComposerDraft();
        if (!draft || !drafts.isDirty || form.action.endsWith('/chat/draft') || form.action.endsWith('/chat/stop')) return;
        event.preventDefault();
        if (form.dataset.draftFlushing === 'true') return;
        form.dataset.draftFlushing = 'true';
        drafts.deferPageHide();
        /** @type {Promise<void>} */
        const fallback = new Promise((resolve) => window.setTimeout(resolve, DRAFT_FLUSH_TIMEOUT_MS));
        void Promise.race([drafts.flush(), fallback]).finally(() => {
            form.dataset.draftFlushed = 'true';
            if (submitter instanceof HTMLButtonElement && submitter.form === form) {
                form.requestSubmit(submitter);
            } else {
                form.requestSubmit();
            }
        });
    });

    document.addEventListener('invalid', event => {
        if (!(event.target instanceof Element)) return;
        const sampling = event.target.closest('[data-sampling]');
        if (sampling instanceof HTMLDetailsElement) sampling.open = true;
    }, true);

    document.addEventListener('input', (event) => {
        const input = event.target;
        if (!(input instanceof Element)) return;
        const imageDialog = input.closest('[data-image-dialog]');
        if (imageDialog instanceof HTMLDialogElement) {
            if (handleWorkflowInput(imageDialog, input)) imageDrafts.handleInput();
            return;
        }
        if (input.closest(EDITABLE_SURFACE_SELECTOR)) input.closest('form')?.setAttribute('data-local-dirty', 'true');
        characters.handleInput(input);
        if (
            input instanceof HTMLInputElement
            && input.matches('[data-colour-override-picker]')
        ) activateColourOverride(input);
        if (!(input instanceof HTMLTextAreaElement)) return;
        composer.autoSizeInput(input);
        if (input.dataset.composerInput === 'true') composer.syncPrimary();
        if (input.dataset.draftSync === 'true') drafts.handleInput();
    });

    document.addEventListener('change', (event) => {
        const control = event.target;
        if (!(control instanceof Element)) return;
        if (control.closest(EDITABLE_SURFACE_SELECTOR)) control.closest('form')?.setAttribute('data-local-dirty', 'true');
        images.handleChange(control);
        characters.handleChange(control);
        handleBackendControlChange(control);
        if (control instanceof HTMLInputElement) {
            if (control.matches('[data-colour-override-picker]')) {
                activateColourOverride(control);
            } else if (control.matches('[data-colour-override-automatic]')) {
                synchronizeColourOverride(colourOverrideContainer(control));
            }
        }
        const autosaveControl = control.closest('[data-live-autosave]');
        if (!(autosaveControl instanceof HTMLElement) || autosaveControl.matches(':disabled')) return;
        const form = autosaveControl.closest('form');
        if (form instanceof HTMLFormElement && form.dataset.liveSubmit === 'true') form.requestSubmit();
    });

    document.addEventListener('focusin', (event) => modelPickers.handleFocusIn(event.target));

    document.addEventListener('pointerdown', (event) => {
        panels.handlePointerDown(event);
        modelPickers.handlePointerDown(event);
        messages.handlePointerDown(event);
        const composerElement = event.target instanceof Element ? event.target.closest('.jouzetsu-composer') : null;
        installComposerResize(composerElement, event, composer);
    });
    document.addEventListener('pointercancel', (event) => panels.handlePointerCancel(event));
    document.addEventListener('click', (event) => messages.handleMessageClick(event));
    document.addEventListener('dblclick', (event) => {
        messages.handleDoubleClick(event);
        if (event.defaultPrevented) return;
        const handle = event.target instanceof Element ? event.target.closest('.jouzetsu-composer-resize-handle') : null;
        if (handle) composer.resetHeight(handle.closest('.jouzetsu-composer'));
    });
    document.addEventListener('touchstart', (event) => messages.handleTouchStart(event));
    document.addEventListener('touchmove', (event) => messages.handleTouchMove(event), { passive: true });
    document.addEventListener('touchcancel', () => messages.handleTouchCancel());
    document.addEventListener('touchend', (event) => messages.handleTouchEnd(event), { passive: false });
    document.addEventListener('toggle', (event) => {
        if (!(event.target instanceof HTMLDetailsElement)) return;
        if (!event.target.open && event.target.closest('[data-workflow-fields]')) updateSettingSummary(event.target);
        if (event.target.matches('[data-composer-menu]')) synchronizeMemoryActions();
        if (event.target.matches(`[data-generation-reasoning], ${COMPOSER_MENU_SELECTOR}`)) {
            composer.scheduleViewportReconciliation();
        }
    }, true);
    document.addEventListener('visibilitychange', synchronizeMemoryActions);
    document.addEventListener('contextmenu', (event) => messages.handleContextMenu(event));
    window.addEventListener('resize', () => messages.closeContextMenu());
    document.addEventListener('scroll', () => messages.closeContextMenu(), true);
    document.addEventListener('scroll', (event) => modelPickers.handleViewportChange(event), true);

    document.addEventListener('keydown', (event) => {
        if (modelPickers.handleKeyDown(event)) return;
        if (composer.handleMenuKeyDown(event)) return;
        if (characters.handleKeyDown(event)) return;
        if (event.key === 'Escape' && messages.closeContextMenu()) {
            event.preventDefault();
            return;
        }
        if (event.key === 'Escape' && document.documentElement.classList.contains('jouzetsu-panel-open')) {
            event.preventDefault();
            panels.close();
            return;
        }
        if (panels.handleTabKeyDown(event)) return;
        const messageInput = event.target;
        if (
            messageInput instanceof HTMLTextAreaElement
            && messageInput.matches('.jouzetsu-message-input')
            && event.key === 'Enter'
            && (event.shiftKey || event.metaKey)
            && !event.altKey
            && !event.isComposing
        ) {
            const form = messageInput.closest('form');
            const primary = form?.querySelector('[data-composer-primary]');
            if (
                form instanceof HTMLFormElement
                && form.dataset.composerGenerating !== 'true'
                && primary instanceof HTMLButtonElement
                && !primary.disabled
            ) {
                event.preventDefault();
                form.requestSubmit(primary);
            }
            return;
        }
        const handle = event.target instanceof Element ? event.target.closest('.jouzetsu-composer-resize-handle') : null;
        const composerElement = handle?.closest('.jouzetsu-composer');
        if (!(composerElement instanceof HTMLElement)) return;
        const currentHeight = composerElement.getBoundingClientRect().height;
        const step = event.shiftKey ? 64 : 24;
        if (event.key === 'ArrowUp') {
            event.preventDefault();
            composer.setHeight(composerElement, currentHeight + step);
        } else if (event.key === 'ArrowDown') {
            event.preventDefault();
            composer.setHeight(composerElement, currentHeight - step);
        } else if (event.key === 'Home') {
            event.preventDefault();
            composer.setHeight(composerElement, composer.minimumHeight(composerElement));
        } else if (event.key === 'End') {
            event.preventDefault();
            composer.setHeight(composerElement, composer.maximumHeight());
        } else if (event.key === 'Escape') {
            event.preventDefault();
            composer.resetHeight(composerElement);
        }
    });

    // Dialogs are replaced by live refreshes; capture their non-bubbling events.
    document.addEventListener('close', (event) => {
        const dialog = event.target;
        if (!(dialog instanceof HTMLDialogElement)) return;
        if (dialog.id === 'message-details-dialog') messages.clearDetailsRequest();
        if (dialog.hasAttribute('data-image-dialog')) void imageDrafts.flush();
        dialog.querySelectorAll('form[data-reset-on-close]').forEach((form) => {
            if (!(form instanceof HTMLFormElement)) return;
            form.reset();
            delete form.dataset.localDirty;
        });
        if (dialog.dataset.modelDialog === 'true') {
            byId(`${dialog.id}-open`)?.focus({preventScroll: true});
            void chat.refreshBackends();
        }
        panels.removeTransientParameters();
        const feedback = dialog.querySelector('.jouzetsu-dialog-feedback');
        if (!dialog.inert && feedback instanceof HTMLElement && !feedback.hidden && feedback.textContent) {
            notices.announce(feedback.textContent, feedback.classList.contains('is-error'));
        }
    }, true);

    characters.initialize();
    synchronizeBackendControls();
    watchBackendQueue();
    document.querySelectorAll('[data-colour-override]').forEach(
        synchronizeColourOverride,
    );
    localizeMessageUpdatedTimes();
    composer.reconcileViewport();
    composer.syncPrimary();
    composer.syncStatusElapsedTimer();
    const initialForm = document.querySelector('.jouzetsu-composer-form');
    if (initialForm instanceof HTMLFormElement && initialForm.dataset.composerMode === 'edit') {
        composer.focusInput(initialForm.querySelector('.jouzetsu-message-input'));
    }
    messages.restoreScrollAfterNavigation();

    window.addEventListener('resize', () => composer.scheduleViewportReconciliation());
    window.addEventListener('resize', () => characters.handleViewportChange());
    window.addEventListener('resize', (event) => modelPickers.handleViewportChange(event));
    window.visualViewport?.addEventListener('resize', () => composer.scheduleViewportReconciliation());
    window.visualViewport?.addEventListener('scroll', () => composer.scheduleViewportReconciliation());
    window.visualViewport?.addEventListener('resize', (event) => modelPickers.handleViewportChange(event));
    window.visualViewport?.addEventListener('scroll', (event) => modelPickers.handleViewportChange(event));
    window.addEventListener('popstate', () => void chat.handlePopstate());
    window.addEventListener('pagehide', () => {
        messages.saveScrollForNavigation();
        drafts.persistOnPageHide();
        imageDrafts.persistOnPageHide();
    });

    bootstrapDeviceCookie();
    deviceActivity.start();
    notices.scheduleInitialDismissal();
    panels.removeTransientParameters();
    panels.synchronizeUtilityTabUrl();

    if ('EventSource' in window && !document.querySelector('[data-testid="access-locked-page"]')) {
        const source = new EventSource('/events');
        source.addEventListener('revoked', () => { source.close(); window.location.assign('/'); });
        /** @param {MessageEvent<unknown>} event */
        const refreshFromEvent = (event) => {
            if (!(event instanceof MessageEvent) || typeof event.data !== 'string') {
                chat.scheduleFullRefresh();
                return;
            }
            try {
                /** @type {unknown} */
                const payload = JSON.parse(event.data);
                if (!isJsonObject(payload)) throw new Error('Invalid state event');
                if (payload?.configuration_changed === true) {
                    if (!isNonNegativeInteger(payload.revision)) throw new Error('Invalid configuration revision');
                    const theme = document.querySelector('link[data-live-theme]');
                    if (theme instanceof HTMLLinkElement) theme.href = `/theme.css?revision=${encodeURIComponent(payload.revision)}`;
                    void chat.refreshSettings(true);
                } else if ((payload?.kind === 'full' || payload?.kind === 'status' || payload?.backends_changed === true) && byId('backends-settings')) {
                    void chat.refreshBackends();
                }
                if (payload?.characters_changed === true && characters.refreshIfNeeded(notices.announce.bind(notices))) return;
                if (payload?.kind === 'full' || payload?.kind === 'config') {
                    chat.scheduleFullRefresh();
                    void chat.refreshPanels();
                } else if (payload?.kind === 'characters' || payload?.kind === 'backends') {
                    return;
                } else if (payload?.kind === 'stream' || payload?.kind === 'status') {
                    chat.scheduleLiveRefresh();
                } else if (payload?.kind === 'draft') {
                    chat.scheduleComposerRefresh();
                } else {
                    chat.scheduleFullRefresh();
                }
            } catch {
                chat.scheduleFullRefresh();
            }
        };
        source.addEventListener('state', refreshFromEvent);
        window.addEventListener('beforeunload', () => source.close(), { once: true });
    }
};
