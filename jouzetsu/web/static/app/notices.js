import { byId } from './dom.js';
import { createIcon } from './icons.js';

const FEEDBACK_SURFACE_SELECTOR = 'dialog, [data-utility-page]';

export const RETRY_DRAFT_NOTICE_ACTION = 'retry-draft';
export const RETRY_IMAGE_DRAFT_NOTICE_ACTION = 'retry-image-draft';
/** @typedef {typeof RETRY_DRAFT_NOTICE_ACTION | typeof RETRY_IMAGE_DRAFT_NOTICE_ACTION} RetryAction */
/** @typedef {RetryAction | ''} NoticeAction */

const NOTICE_DISMISS_DELAY_MS = 3600;
const ERROR_NOTICE_DISMISS_DELAY_MS = 8000;

export class NoticeController {
    #dismissTimer = 0;

    dismiss() {
        const area = byId('notice-area');
        if (this.#dismissTimer) window.clearTimeout(this.#dismissTimer);
        this.#dismissTimer = 0;
        area?.querySelectorAll('[data-notice-kind]').forEach((notice) => notice.remove());
    }

    /** @param {string} message @param {NoticeAction} [action] */
    announce(message, isError = false, action = '') {
        const area = byId('notice-area');
        if (!area || !message) return;
        const notice = this.#build(message, isError, action);
        this.dismiss();
        area.prepend(notice);
        this.scheduleDismissal(notice, isError);
    }

    /** @param {HTMLFormElement | null} form @param {string} message @param {NoticeAction} [action] */
    announceForForm(form, message, isError = false, action = '') {
        const dialog = this.#dialogForForm(form);
        if (!dialog) { this.announce(message, isError, action); return; }
        let feedback = this.#dialogFeedback(dialog, form);
        if (!feedback) {
            feedback = document.createElement('div');
            feedback.dataset.dialogFeedback = 'true';
            dialog.firstElementChild?.prepend(feedback);
        }
        const notice = this.#build(message, isError, action);
        feedback.replaceChildren(...notice.childNodes);
        feedback.className = `jouzetsu-dialog-feedback${isError ? ' is-error' : ''}`;
        feedback.setAttribute('role', isError ? 'alert' : 'status');
        feedback.hidden = false;
    }

    /** @param {HTMLFormElement | null} form */
    clearForForm(form) {
        const dialog = form?.isConnected ? form.closest(FEEDBACK_SURFACE_SELECTOR) : this.#dialogForForm(form);
        const feedback = dialog && this.#dialogFeedback(dialog, form);
        if (feedback) { feedback.replaceChildren(); feedback.hidden = true; }
    }

    /** @param {HTMLElement} current @param {HTMLElement} next */
    preserveSurfaceFeedback(current, next) {
        for (const feedback of current.querySelectorAll('[data-dialog-feedback]')) {
            if (!(feedback instanceof HTMLElement) || feedback.hidden || !feedback.textContent) continue;
            const dialogId = feedback.closest(FEEDBACK_SURFACE_SELECTOR)?.id;
            if (!dialogId) throw new Error('Feedback must belong to a named settings page or dialog.');
            const dialog = next.id === dialogId ? next : next.querySelector(`#${CSS.escape(dialogId)}`);
            if (!dialog) continue;
            const replacement = this.#dialogFeedback(dialog);
            if (replacement) replacement.replaceWith(feedback.cloneNode(true));
            else dialog.firstElementChild?.prepend(feedback.cloneNode(true));
        }
    }

    /** @param {HTMLFormElement | null} form */
    #dialogForForm(form) {
        let source = form?.closest(FEEDBACK_SURFACE_SELECTOR);
        while (source) {
            const dialog = byId(source.id);
            if (dialog instanceof HTMLElement && (!(dialog instanceof HTMLDialogElement) || dialog.open)) return dialog;
            source = source.parentElement?.closest(FEEDBACK_SURFACE_SELECTOR);
        }
        return null;
    }

    /** @param {Element} dialog @param {HTMLFormElement | null} [form] */
    #dialogFeedback(dialog, form = null) {
        const group = form?.closest('[data-feedback-group]') ?? null;
        for (const feedback of (group ?? dialog).querySelectorAll('[data-dialog-feedback]')) {
            if (feedback instanceof HTMLElement && feedback.closest(FEEDBACK_SURFACE_SELECTOR) === dialog
                && feedback.closest('[data-feedback-group]') === group) return feedback;
        }
        return null;
    }

    /** @param {HTMLElement} notice @param {boolean} isError */
    scheduleDismissal(notice, isError) {
        if (this.#dismissTimer) window.clearTimeout(this.#dismissTimer);
        this.#dismissTimer = window.setTimeout(() => {
            if (notice.isConnected) this.dismiss();
        }, isError ? ERROR_NOTICE_DISMISS_DELAY_MS : NOTICE_DISMISS_DELAY_MS);
    }

    scheduleInitialDismissal() {
        const notice = byId('notice-area')?.querySelector('[data-notice-kind]');
        if (notice instanceof HTMLElement) {
            this.scheduleDismissal(notice, notice.dataset.noticeKind === 'error');
        }
    }

    /** @param {string} message @param {boolean} isError @param {NoticeAction} action */
    #build(message, isError, action) {
        const notice = document.createElement('div');
        notice.className = isError ? 'jouzetsu-notice jouzetsu-notice-error' : 'jouzetsu-notice';
        notice.dataset.noticeKind = isError ? 'error' : 'success';
        notice.dataset.noticeDismiss = 'true';
        notice.setAttribute('role', isError ? 'alert' : 'status');
        if (isError) notice.append(createIcon('warning', 'jouzetsu-svg-icon jouzetsu-error-icon'));
        const text = document.createElement('span');
        text.className = 'jouzetsu-notice-message';
        text.textContent = message;
        notice.append(text);
        if (action) {
            const retry = document.createElement('button');
            retry.type = 'button';
            retry.className = 'jouzetsu-notice-action';
            retry.dataset.noticeAction = action;
            retry.textContent = 'Retry';
            notice.append(retry);
        }
        return notice;
    }
}
