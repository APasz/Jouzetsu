import { scopeChatForm } from './forms.js';
import { byId, chatFragmentUrl, localizeMessageDetailsTimes, parseFragment } from './dom.js';
import { createImageViewer } from './image-viewer.js';

const DOUBLE_TAP_DELAY_MS = 350;
const LONG_PRESS_DELAY_MS = 550;
const LONG_PRESS_MOVE_TOLERANCE_PX = 12;
const DOUBLE_SWIPE_DELAY_MS = 1000;
const SWIPE_MIN_DISTANCE_PX = 40;
const SWIPE_MAX_HORIZONTAL_DISTANCE_PX = 72;
const CONTINUE_SWIPE_BOTTOM_THRESHOLD_PX = 160;
const SCROLL_TOLERANCE_PX = 1;
const MESSAGE_SCROLL_STATE_KEY = 'jouzetsu-message-scroll-v1';
const MESSAGE_REMOVAL_FADE_MS = 180;
const MESSAGE_REMOVAL_COLLAPSE_MS = 150;
const ACTIVE_MESSAGE_SELECTOR = '[data-message-id]:not(.is-removing)';
const STREAMING_MESSAGE_ID = 'streaming-message';

/** @typedef {{messageId: string, relativeTop: number | null}} ReplyAnchor */

/** @param {string} chatId */
const scrollKey = (chatId) => `${MESSAGE_SCROLL_STATE_KEY}-${chatId}`;

/**
 * A regenerated preview takes the original message's ID when committed.
 * @param {HTMLElement} reply
 * @returns {string}
 */
const replyId = (reply) => {
    const id = reply.dataset.replacementId || reply.dataset.messageId;
    if (!id) throw new Error('A reply must have a message ID.');
    return id;
};

/** @param {HTMLElement} messages */
const bottomOf = (messages) => messages.scrollHeight - messages.clientHeight;

/** @param {HTMLElement} messages */
const isNearBottom = (messages, threshold = SCROLL_TOLERANCE_PX) => bottomOf(messages) - messages.scrollTop <= threshold;

export class MessageController {
    #lastTouchedId = '';
    #lastTouchAt = 0;
    #touchCount = 0;
    #longPressTimer = 0;
    /** @type {{identifier: number, messageId: string, x: number, y: number} | null} */
    #longPressTouch = null;
    #longPressOpened = false;
    #pendingScrollTimer = 0;
    #swipeStartId = '';
    #swipeStartX = 0;
    #swipeStartY = 0;
    #lastSwipedId = '';
    #lastSwipeAt = 0;
    #continueArmTimer = 0;
    /** @type {HTMLButtonElement | null} */
    #armedContinueControl = null;
    /** @type {HTMLElement | null} */
    #scrollContainer = null;
    /** @type {ResizeObserver | null} */
    #scrollContainerObserver = null;
    #lastScrollTop = 0;
    /** @type {number | null} Requested reading offset, even while unloaded images make it unreachable. */
    #readingTop = null;
    /** @type {string | null} Reply the reader explicitly scrolled past the first line to follow. */
    #followThroughId = null;
    #detailsRequest = 0;
    /** @type {ReturnType<typeof createImageViewer> | null} */
    #viewer = null;
    /** @type {Map<string, number | null>} */
    #scrollPositions = new Map();

    #recordScroll = () => {
        const messages = this.#scrollContainer;
        if (!messages) return;
        const top = messages.scrollTop;
        // Ignore our own delayed scroll events, including writes clamped by the browser.
        if (top === this.#lastScrollTop) return;
        const movedDown = top > this.#lastScrollTop;
        this.#lastScrollTop = top;
        if (!isNearBottom(messages)) {
            this.#readingTop = top;
            this.#followThroughId = null;
        } else if (movedDown) {
            this.#readingTop = null;
            const reply = byId(STREAMING_MESSAGE_ID);
            this.#followThroughId = reply && this.#relativeMessageTop(messages, reply) < -SCROLL_TOLERANCE_PX
                ? replyId(reply) : null;
        }
    };

    /**
     * Fade a confirmed removal before closing its space without delaying chat updates.
     * @param {HTMLElement} message
     * @returns {void}
     */
    animateRemoval(message) {
        const messages = message.parentElement;
        if (!messages || message.classList.contains('is-removing')) return;
        if (message.contains(document.activeElement)) {
            const input = document.querySelector('.jouzetsu-message-input');
            if (input instanceof HTMLTextAreaElement) input.focus({ preventScroll: true });
        }
        if (window.matchMedia('(prefers-reduced-motion: reduce)').matches || typeof message.animate !== 'function') {
            message.remove();
            return;
        }
        const height = `${message.getBoundingClientRect().height}px`;
        const marginBottom = window.getComputedStyle(message).marginBottom;
        const rowGap = window.getComputedStyle(messages).rowGap;
        const gap = rowGap === 'normal' || messages.children.length < 2 ? 0 : Number.parseFloat(rowGap);
        const duration = MESSAGE_REMOVAL_FADE_MS + MESSAGE_REMOVAL_COLLAPSE_MS;
        message.classList.add('is-removing');
        message.inert = true;
        message.setAttribute('aria-hidden', 'true');
        const animation = message.animate([
            { height, marginBottom, opacity: 1, transform: 'scale(1)', easing: 'ease-out' },
            {
                height, marginBottom, opacity: 0, transform: 'scale(0.97)',
                offset: MESSAGE_REMOVAL_FADE_MS / duration, easing: 'ease-in-out',
            },
            { height: '0px', marginBottom: `${-gap}px`, opacity: 0, transform: 'scale(0.97)' },
        ], { duration, fill: 'forwards' });
        const finish = () => {
            message.remove();
            animation.cancel();
        };
        void animation.finished.then(finish, finish);
    }

    watchScrollContainer() {
        const messages = byId('message-list');
        if (messages === this.#scrollContainer) return;
        this.#scrollContainer?.removeEventListener('scroll', this.#recordScroll);
        this.#scrollContainerObserver?.disconnect();
        this.#scrollContainerObserver = null;
        this.#scrollContainer = messages;
        if (!messages) return;
        this.#lastScrollTop = messages.scrollTop;
        messages.addEventListener('scroll', this.#recordScroll, { passive: true });
        if (typeof window.ResizeObserver !== 'function') return;
        const transcript = messages.querySelector('.jouzetsu-messages');
        if (!transcript) throw new Error('The message viewport has no transcript.');
        this.#scrollContainerObserver = new ResizeObserver(() => {
            if (this.#scrollContainer !== messages) return;
            this.#recordScroll();
            if (this.#readingTop === null) this.#followLatest(messages);
            else if (this.#readingTop > this.#lastScrollTop) this.#setScrollTop(messages, this.#readingTop);
        });
        this.#scrollContainerObserver.observe(messages);
        // Lazy images can change the height of the transcript without resizing its viewport.
        this.#scrollContainerObserver.observe(transcript);
    }

    resumeFollowing() {
        this.#readingTop = null;
        this.#followThroughId = null;
        this.#lastScrollTop = this.#scrollContainer?.scrollTop ?? 0;
    }

    /** @returns {ReplyAnchor | null} */
    captureStreamingMessageAnchor() {
        this.#recordScroll();
        const reply = byId(STREAMING_MESSAGE_ID);
        if (!reply || !this.#scrollContainer) return null;
        return {
            messageId: replyId(reply),
            relativeTop: this.#readingTop === null ? null : this.#relativeMessageTop(this.#scrollContainer, reply),
        };
    }

    /** @param {ReplyAnchor | null} anchor */
    reconcileScroll(anchor) {
        const messages = this.#scrollContainer;
        if (!messages) return;
        // The final chunk can arrive after the streaming marker has gone.
        const reply = byId(STREAMING_MESSAGE_ID) || (anchor && this.#messageById(anchor.messageId));
        if (this.#readingTop === null) {
            this.#followLatest(messages, reply);
            return;
        }
        if (anchor && anchor.relativeTop !== null && anchor.relativeTop <= SCROLL_TOLERANCE_PX
            && reply && replyId(reply) === anchor.messageId) {
            this.#readingTop = messages.scrollTop + this.#relativeMessageTop(messages, reply) - anchor.relativeTop;
        }
        this.#setScrollTop(messages, this.#readingTop);
    }

    /**
     * Follow a text reply to its first line unless the reader explicitly chose its tail.
     * @param {HTMLElement} messages
     * @param {HTMLElement | null} reply
     */
    #followLatest(messages, reply = byId(STREAMING_MESSAGE_ID)) {
        const followThrough = reply !== null && this.#followThroughId === replyId(reply);
        const streaming = reply?.id === STREAMING_MESSAGE_ID;
        if (!streaming || !followThrough) this.#followThroughId = null;
        // Closing Thinking can move an aligned reply back below the top.
        this.#followTo(messages, followThrough || reply?.dataset.generatedImage ? null : reply, streaming);
    }

    /**
     * Stop at the start of long content so the reader can see its first line.
     * @param {HTMLElement} messages
     * @param {HTMLElement | null} content
     */
    #followTo(messages, content, streaming = false) {
        const bottom = bottomOf(messages);
        const start = content ? messages.scrollTop + this.#relativeMessageTop(messages, content) : bottom;
        this.#setScrollTop(messages, Math.min(bottom, start));
        this.#readingTop = !streaming && !isNearBottom(messages) ? this.#lastScrollTop : null;
    }

    saveScrollForNavigation() {
        const messages = this.#scrollContainer;
        const chatId = byId('chat-fragment')?.dataset.chatId;
        if (!messages || !chatId) return;
        this.#recordScroll();
        const top = this.#readingTop ?? (isNearBottom(messages) ? null : messages.scrollTop);
        this.#scrollPositions.set(chatId, top);
        try {
            if (top === null) window.sessionStorage.removeItem(scrollKey(chatId));
            else window.sessionStorage.setItem(scrollKey(chatId), String(top));
        } catch {
            // Navigation is still safe if browser storage is unavailable.
        }
    }

    restoreScrollAfterNavigation() {
        const messages = this.#scrollContainer;
        const chatId = byId('chat-fragment')?.dataset.chatId;
        if (!messages || !chatId) return;
        let top = this.#scrollPositions.get(chatId);
        if (top === undefined) {
            try {
                const saved = window.sessionStorage.getItem(scrollKey(chatId));
                if (saved !== null) top = Number(saved);
            } catch { /* In-memory positions still work when browser storage is unavailable. */ }
        }
        this.#followThroughId = null;
        if (typeof top === 'number' && Number.isFinite(top) && top >= 0) {
            this.#readingTop = top;
            this.#setScrollTop(messages, top);
        } else this.#followLatest(messages);
    }

    /**
     * @param {HTMLElement} content
     * @returns {boolean} Whether the update belongs to the rendered reply.
     */
    syncStreamingContent(content) {
        const reply = byId(STREAMING_MESSAGE_ID);
        const message = reply?.querySelector('[data-streaming-message-id]');
        if (!(message instanceof HTMLElement)
            || message.dataset.streamingMessageId !== content.dataset.liveStreamingMessageId) return false;
        const text = content.dataset.liveStreamingText;
        if (!text || text === message.dataset.streamingText) return true;
        message.replaceChildren(...content.childNodes);
        message.dataset.streamingText = text;
        // ResizeObserver follows actual height changes once per layout, even for simultaneous composer updates.
        if (!this.#scrollContainerObserver && this.#scrollContainer && this.#readingTop === null) {
            this.#followLatest(this.#scrollContainer, reply);
        }
        return true;
    }

    closeContextMenu() {
        this.#cancelLongPress();
        const menu = byId('message-context-menu');
        if (!(menu instanceof HTMLElement) || menu.hidden) return false;
        menu.hidden = true;
        return true;
    }

    /** @param {HTMLElement} message @param {number} clientX @param {number} clientY */
    openContextMenu(message, clientX, clientY) {
        const menu = byId('message-context-menu');
        if (!(menu instanceof HTMLElement)) return;
        const messageId = message.dataset.messageId || '';
        menu.dataset.messageId = messageId;
        this.#syncContextMenuForkAction(menu, messageId);
        const bounds = message.getBoundingClientRect();
        const defaultX = bounds.left + Math.min(bounds.width / 2, 24);
        const defaultY = bounds.top + Math.min(bounds.height / 2, 24);
        menu.hidden = false;
        const menuBounds = menu.getBoundingClientRect();
        const margin = 8;
        menu.style.left = `${Math.max(margin, Math.min(clientX || defaultX, window.innerWidth - menuBounds.width - margin))}px`;
        menu.style.top = `${Math.max(margin, Math.min(clientY || defaultY, window.innerHeight - menuBounds.height - margin))}px`;
        const action = menu.querySelector('[data-message-copy]');
        if (action instanceof HTMLButtonElement) action.focus({ preventScroll: true });
    }

    openDetails() {
        const menu = byId('message-context-menu');
        const dialog = byId('message-details-dialog');
        if (!(menu instanceof HTMLElement) || !(dialog instanceof HTMLDialogElement) || dialog.open) return;
        const messageId = menu.dataset.messageId || '';
        if (!messageId) return;
        this.closeContextMenu();
        dialog.showModal();
        void this.#loadDetails(dialog, messageId);
    }

    async copySelectedMessage() {
        const menu = byId('message-context-menu');
        if (!(menu instanceof HTMLElement)) return false;
        const message = this.#messageById(menu.dataset.messageId);
        const content = message?.querySelector('.jouzetsu-message-text');
        this.closeContextMenu();
        if (!message || !(content instanceof HTMLElement)) return false;
        return this.#copyText(message.dataset.generatedImage ? content.textContent ?? '' : content.innerText);
    }

    /** @param {HTMLAnchorElement} link */
    openImage(link) {
        if (!link.matches('.jouzetsu-image-grid a')) return false;
        const dialog = byId(link.getAttribute('aria-controls') || '');
        if (!(dialog instanceof HTMLDialogElement)) return false;
        this.#viewer ??= createImageViewer(dialog, (id) => this.#messageById(id));
        this.#viewer.open(link);
        return true;
    }

    refreshOpenDialogs() {
        this.#viewer?.synchronize();
        const dialog = byId('message-details-dialog');
        if (!(dialog instanceof HTMLDialogElement) || !dialog.open) return;
        const messageId = dialog.dataset.messageDetailsMessageId || '';
        if (!messageId) {
            dialog.close();
            return;
        }
        void this.#loadDetails(dialog, messageId);
    }

    clearDetailsRequest() {
        this.#detailsRequest += 1;
        const dialog = byId('message-details-dialog');
        if (dialog instanceof HTMLDialogElement) delete dialog.dataset.messageDetailsMessageId;
    }

    /** @param {MouseEvent} event */
    handleContextMenu(event) {
        const message = this.#messageForTarget(event.target);
        if (!message) return;
        event.preventDefault();
        if (this.#longPressTouch) this.#longPressOpened = true;
        this.#cancelLongPress();
        this.openContextMenu(message, event.clientX, event.clientY);
    }

    /** @param {PointerEvent} event */
    handlePointerDown(event) {
        const menu = byId('message-context-menu');
        if (menu && event.target instanceof Node && !menu.contains(event.target)) this.closeContextMenu();
    }

    /** @param {MouseEvent} event */
    handleMessageClick(event) {
        const details = event.target instanceof Element
            ? event.target.closest('.jouzetsu-image-prompt > summary')?.parentElement : null;
        if (details instanceof HTMLDetailsElement) {
            // Wait for the native details toggle, before resize observers follow the new bottom.
            window.requestAnimationFrame(() => {
                const messages = this.#scrollContainer;
                if (!messages?.contains(details)) return;
                if (details.open && this.#readingTop === null) this.#followTo(messages, details);
                else if (!details.open && isNearBottom(messages)) this.resumeFollowing();
            });
            return;
        }
        const message = this.#messageForTarget(event.target);
        if (message && event.detail === 2) {
            event.preventDefault();
            this.#queueTopScroll(message);
        } else if (message && event.detail === 3) {
            event.preventDefault();
            this.#cancelPendingScroll();
            this.#scrollMessageTo(message, 'end');
        }
    }

    /** @param {MouseEvent} event */
    handleDoubleClick(event) {
        if (this.#messageForTarget(event.target)) event.preventDefault();
    }

    /** @param {TouchEvent} event */
    handleTouchStart(event) {
        this.#cancelLongPress();
        this.#longPressOpened = false;
        if (event.touches.length !== 1) {
            this.#clearSwipeStart();
            this.#clearSwipeSequence();
            return;
        }
        const message = this.#messageForTarget(event.target);
        const messages = byId('message-list');
        const touch = event.touches.item(0);
        if (!(message instanceof HTMLElement) || !(messages instanceof HTMLElement) || !touch) {
            this.#clearSwipeStart();
            this.#clearSwipeSequence();
            return;
        }
        const messageId = message.dataset.messageId || '';
        this.#longPressTouch = {
            identifier: touch.identifier, messageId, x: touch.clientX, y: touch.clientY,
        };
        this.#longPressTimer = window.setTimeout(() => {
            this.#longPressTimer = 0;
            const held = this.#longPressTouch;
            if (!held) return;
            const currentMessage = this.#messageById(held.messageId);
            if (!currentMessage) return;
            this.#longPressOpened = true;
            this.#lastTouchedId = '';
            this.#touchCount = 0;
            this.#cancelPendingScroll();
            this.#clearSwipeStart();
            this.#clearSwipeSequence();
            this.openContextMenu(currentMessage, held.x, held.y);
        }, LONG_PRESS_DELAY_MS);
        const now = performance.now();
        const continuingSwipe = messageId === this.#lastSwipedId && now - this.#lastSwipeAt <= DOUBLE_SWIPE_DELAY_MS;
        if (
            !messageId
            || !this.#isLastMessage(message, messages)
            || !this.#continueControl(message)
            || (!isNearBottom(messages, CONTINUE_SWIPE_BOTTOM_THRESHOLD_PX) && !continuingSwipe)
        ) {
            this.#clearSwipeStart();
            this.#clearSwipeSequence();
            return;
        }
        this.#swipeStartId = messageId;
        this.#swipeStartX = touch.clientX;
        this.#swipeStartY = touch.clientY;
    }

    /** @param {TouchEvent} event */
    handleTouchMove(event) {
        const held = this.#longPressTouch;
        if (!held) return;
        const touch = event.touches.length === 1 ? event.touches.item(0) : null;
        if (!touch || touch.identifier !== held.identifier
            || Math.hypot(touch.clientX - held.x, touch.clientY - held.y) > LONG_PRESS_MOVE_TOLERANCE_PX) {
            this.#cancelLongPress();
        }
    }

    handleTouchCancel() {
        this.#cancelLongPress();
        this.#longPressOpened = false;
        this.#clearSwipeStart();
    }

    /** @param {TouchEvent} event */
    handleTouchEnd(event) {
        this.#cancelLongPress();
        if (this.#longPressOpened) {
            this.#longPressOpened = false;
            event.preventDefault();
            return;
        }
        if (event.touches.length) return;
        const message = this.#messageForTarget(event.target);
        const touch = event.changedTouches.item(0);
        const messageId = message?.dataset.messageId || '';
        const verticalDistance = touch ? this.#swipeStartY - touch.clientY : 0;
        const horizontalDistance = touch ? Math.abs(this.#swipeStartX - touch.clientX) : 0;
        const isUpwardSwipe = (
            message instanceof HTMLElement
            && messageId === this.#swipeStartId
            && verticalDistance >= SWIPE_MIN_DISTANCE_PX
            && horizontalDistance <= SWIPE_MAX_HORIZONTAL_DISTANCE_PX
        );
        this.#clearSwipeStart();
        if (isUpwardSwipe) {
            this.#lastTouchedId = '';
            this.#lastTouchAt = 0;
            this.#touchCount = 0;
            this.#cancelPendingScroll();
            const now = performance.now();
            const completesDoubleSwipe = messageId === this.#lastSwipedId && now - this.#lastSwipeAt <= DOUBLE_SWIPE_DELAY_MS;
            if (completesDoubleSwipe) {
                this.#clearSwipeSequence();
                if (this.#invokeContinue(message)) event.preventDefault();
                return;
            }
            this.#lastSwipedId = messageId;
            this.#lastSwipeAt = now;
            this.#armContinueSwipe(this.#continueControl(message));
            return;
        }
        this.#clearSwipeSequence();
        if (!message) return;
        const now = performance.now();
        const isContinuation = messageId === this.#lastTouchedId && now - this.#lastTouchAt <= DOUBLE_TAP_DELAY_MS;
        this.#touchCount = isContinuation ? this.#touchCount + 1 : 1;
        this.#lastTouchedId = messageId;
        this.#lastTouchAt = now;
        if (this.#touchCount === 1) return;
        event.preventDefault();
        if (this.#touchCount === 2) {
            this.#queueTopScroll(message);
            return;
        }
        this.#lastTouchedId = '';
        this.#lastTouchAt = 0;
        this.#touchCount = 0;
        this.#cancelPendingScroll();
        this.#scrollMessageTo(message, 'end');
    }

    /** @param {EventTarget | null} target */
    #messageForTarget(target) {
        if (!(target instanceof Element) || target.closest('button, a, input, textarea, select, label, summary')) return null;
        const message = target.closest(ACTIVE_MESSAGE_SELECTOR);
        return message instanceof HTMLElement ? message : null;
    }

    /** @param {HTMLElement} message @param {'start' | 'end'} block */
    #scrollMessageTo(message, block) {
        if (this.#scrollContainer?.contains(message)) {
            this.#readingTop = this.#scrollContainer.scrollTop;
            this.#followThroughId = null;
        }
        const reducedMotion = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
        message.scrollIntoView({ behavior: reducedMotion ? 'auto' : 'smooth', block, inline: 'nearest' });
    }

    /** @param {HTMLDialogElement} dialog */
    #detailsContent(dialog) {
        const content = dialog.querySelector('#message-details-content');
        return content instanceof HTMLElement ? content : null;
    }

    /** @param {HTMLDialogElement} dialog @param {string} message */
    #setDetailsStatus(dialog, message) {
        const content = this.#detailsContent(dialog);
        if (!content) return;
        const status = document.createElement('p');
        status.className = 'jouzetsu-message-details-status';
        status.textContent = message;
        content.replaceChildren(status);
    }

    /** @param {HTMLElement} menu @param {string} messageId */
    #syncContextMenuForkAction(menu, messageId) {
        const form = menu.querySelector('[data-message-context-fork-form]');
        const button = form?.querySelector('button');
        if (!(form instanceof HTMLFormElement) || !(button instanceof HTMLButtonElement)) return;
        const composer = document.querySelector('.jouzetsu-composer-form');
        const isGenerating = composer instanceof HTMLFormElement && composer.dataset.composerGenerating === 'true';
        const canFork = Boolean(messageId) && !isGenerating;
        scopeChatForm(form);
        form.action = canFork ? `/messages/${encodeURIComponent(messageId)}/fork` : '';
        form.hidden = !canFork;
        button.disabled = !canFork;
    }

    /** @param {string} text */
    async #copyText(text) {
        if (navigator.clipboard?.writeText) {
            try {
                await navigator.clipboard.writeText(text);
                return true;
            } catch {
                // Local HTTP instances may not expose the modern Clipboard API.
            }
        }
        if (!document.body) return false;
        const textarea = document.createElement('textarea');
        textarea.value = text;
        textarea.setAttribute('readonly', '');
        textarea.setAttribute('aria-hidden', 'true');
        textarea.style.position = 'fixed';
        textarea.style.opacity = '0';
        document.body.append(textarea);
        try {
            textarea.focus({ preventScroll: true });
            textarea.select();
            return document.execCommand('copy');
        } catch {
            return false;
        } finally {
            textarea.remove();
        }
    }

    /** @param {HTMLDialogElement} dialog @param {string} messageId */
    async #loadDetails(dialog, messageId) {
        const request = this.#detailsRequest + 1;
        this.#detailsRequest = request;
        dialog.dataset.messageDetailsMessageId = messageId;
        this.#setDetailsStatus(dialog, 'Loading message details…');
        try {
            const response = await window.fetch(chatFragmentUrl(`/fragments/messages/${encodeURIComponent(messageId)}/details`), {
                headers: { 'HX-Request': 'true' },
                cache: 'no-store',
            });
            if (response.status === 403) {
                window.location.reload();
                return;
            }
            if (!response.ok) throw new Error(`Message details request failed: ${response.status}`);
            const markup = await response.text();
            if (request !== this.#detailsRequest || !dialog.open || dialog.dataset.messageDetailsMessageId !== messageId) return;
            const next = parseFragment(markup, 'message-details-content');
            if (!next) throw new Error('Message details fragment was malformed');
            const current = this.#detailsContent(dialog);
            if (!current) return;
            current.replaceWith(next);
            localizeMessageDetailsTimes(next);
        } catch {
            if (request === this.#detailsRequest && dialog.open && dialog.dataset.messageDetailsMessageId === messageId) {
                this.#setDetailsStatus(dialog, 'Message details are no longer available.');
            }
        }
    }

    /** @param {HTMLElement} message */
    #continueControl(message) {
        const control = message.querySelector('[data-message-action="continue"]');
        return control instanceof HTMLButtonElement && !control.disabled ? control : null;
    }

    /** @param {HTMLElement} message @param {HTMLElement} messages */
    #isLastMessage(message, messages) {
        const elements = messages.querySelectorAll(ACTIVE_MESSAGE_SELECTOR);
        return elements.item(elements.length - 1) === message;
    }

    #clearSwipeStart() {
        this.#swipeStartId = '';
        this.#swipeStartX = 0;
        this.#swipeStartY = 0;
    }

    #cancelLongPress() {
        if (this.#longPressTimer) window.clearTimeout(this.#longPressTimer);
        this.#longPressTimer = 0;
        this.#longPressTouch = null;
    }

    #clearContinueArm() {
        if (this.#continueArmTimer) window.clearTimeout(this.#continueArmTimer);
        this.#continueArmTimer = 0;
        this.#armedContinueControl?.classList.remove('is-swipe-armed');
        this.#armedContinueControl = null;
    }

    /** @param {HTMLButtonElement | null} control */
    #armContinueSwipe(control) {
        this.#clearContinueArm();
        if (!control) return;
        this.#armedContinueControl = control;
        control.classList.add('is-swipe-armed');
        this.#continueArmTimer = window.setTimeout(() => this.#clearContinueArm(), DOUBLE_SWIPE_DELAY_MS);
    }

    #clearSwipeSequence() {
        this.#lastSwipedId = '';
        this.#lastSwipeAt = 0;
        this.#clearContinueArm();
    }

    /** @param {HTMLElement} message */
    #invokeContinue(message) {
        const control = this.#continueControl(message);
        const form = control?.closest('form');
        if (!(control instanceof HTMLButtonElement) || !(form instanceof HTMLFormElement)) return false;
        form.requestSubmit(control);
        return true;
    }

    #cancelPendingScroll() {
        if (this.#pendingScrollTimer) window.clearTimeout(this.#pendingScrollTimer);
        this.#pendingScrollTimer = 0;
    }

    /** @param {string | undefined} messageId */
    #messageById(messageId) {
        if (!messageId) return null;
        const selector = `${ACTIVE_MESSAGE_SELECTOR}[data-message-id="${CSS.escape(messageId)}"]`;
        const message = this.#scrollContainer?.querySelector(selector);
        return message instanceof HTMLElement ? message : null;
    }

    /**
     * @param {HTMLElement} messages
     * @param {number} top
     */
    #setScrollTop(messages, top) {
        if (Math.abs(messages.scrollTop - top) >= SCROLL_TOLERANCE_PX) messages.scrollTop = top;
        this.#lastScrollTop = messages.scrollTop;
    }

    /**
     * @param {HTMLElement} messages
     * @param {HTMLElement} message
     */
    #relativeMessageTop(messages, message) {
        return message.getBoundingClientRect().top - messages.getBoundingClientRect().top;
    }

    /** @param {HTMLElement} message */
    #queueTopScroll(message) {
        this.#cancelPendingScroll();
        this.#pendingScrollTimer = window.setTimeout(() => {
            this.#pendingScrollTimer = 0;
            if (message.isConnected) this.#scrollMessageTo(message, 'start');
        }, DOUBLE_TAP_DELAY_MS);
    }
}
