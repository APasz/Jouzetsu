import { byId } from './dom.js';

/** @param {MouseEvent} event @returns {HTMLDialogElement | null} */
const dialogBackdropAt = (event) => {
    const dialog = event.target;
    if (!(dialog instanceof HTMLDialogElement) || !dialog.open) return null;
    const { left, right, top, bottom } = dialog.getBoundingClientRect();
    const { clientX, clientY } = event;
    return clientX < left || clientX >= right || clientY < top || clientY >= bottom ? dialog : null;
};

export class PanelController {
    /** @type {HTMLElement | null} */
    #opener = null;
    /** @type {(name: string) => void} */
    #refreshPanel = () => {};
    /** @type {{dialog: HTMLDialogElement, pointerId: number} | null} */
    #backdropPress = null;

    /** @param {(name: string) => void} refreshPanel */
    setRefreshPanel(refreshPanel) {
        this.#refreshPanel = refreshPanel;
    }

    /** @param {string} name @param {Element} opener */
    open(name, opener) {
        const panel = byId(`${name}-panel`);
        if (!(panel instanceof HTMLElement)) return;
        this.close({ restoreFocus: false, refresh: false });
        this.#opener = opener instanceof HTMLElement ? opener : null;
        panel.classList.add('is-open');
        this.#setPanelAccessibility(panel, true);
        this.#setChatAccessibility(true);
        document.documentElement.classList.add('jouzetsu-panel-open');
        const focusTarget = panel.querySelector('button, a, input, select, textarea, [tabindex]:not([tabindex="-1"])');
        if (focusTarget instanceof HTMLElement) {
            window.requestAnimationFrame(() => {
                if (panel.classList.contains('is-open') && !panel.contains(document.activeElement)) {
                    focusTarget.focus({ preventScroll: true });
                }
            });
        }
    }

    close({ restoreFocus = true, refresh = true } = {}) {
        /** @type {string[]} */
        const closedNames = [];
        this.#setChatAccessibility(false);
        if (restoreFocus && this.#opener instanceof HTMLElement) this.#opener.focus({ preventScroll: true });
        document.querySelectorAll('.jouzetsu-panel').forEach((panel) => {
            if (!(panel instanceof HTMLElement)) return;
            if (panel.classList.contains('is-open') && panel.dataset.panelName) closedNames.push(panel.dataset.panelName);
            panel.classList.remove('is-open');
            this.#setPanelAccessibility(panel, false);
        });
        document.documentElement.classList.remove('jouzetsu-panel-open');
        this.#opener = null;
        if (refresh) closedNames.forEach((name) => void this.#refreshPanel(name));
    }

    removeTransientParameters() {
        const url = new URL(window.location.href);
        const names = ['dialog', 'notice', 'error'];
        if (!document.querySelector('[data-utility-page]')) names.push('tab');
        if (!names.some((name) => url.searchParams.has(name))) return;
        names.forEach((name) => url.searchParams.delete(name));
        window.history.replaceState({}, '', `${url.pathname}${url.search}${url.hash}`);
    }

    /** @param {HTMLElement | null} dialog */
    closeDialog(dialog) {
        if (dialog instanceof HTMLDialogElement && dialog.open) dialog.close();
        else this.removeTransientParameters();
    }

    /** @param {PointerEvent} event */
    handlePointerDown(event) {
        const dialog = event.isPrimary && event.button === 0 ? dialogBackdropAt(event) : null;
        this.#backdropPress = dialog ? { dialog, pointerId: event.pointerId } : null;
    }

    /** @param {PointerEvent} event */
    handlePointerCancel(event) {
        if (event.pointerId === this.#backdropPress?.pointerId) this.#backdropPress = null;
    }

    /** @param {MouseEvent} event */
    handleBackdropClick(event) {
        // A drag from a text field can dispatch a click on the dialog at the release coordinates.
        const press = this.#backdropPress;
        if (!press) return;
        this.#backdropPress = null;
        if (event instanceof PointerEvent && event.pointerId !== press.pointerId) return;
        if (dialogBackdropAt(event) === press.dialog) press.dialog.close();
    }

    /** @param {Element} tab */
    activateTab(tab, focus = false, updateHistory = true) {
        if (!(tab instanceof HTMLButtonElement)) return;
        const tabList = tab.closest('[data-tab-list]');
        if (!(tabList instanceof HTMLElement)) return;
        const tabs = this.#tabButtons(tabList);
        if (!tabs.includes(tab)) return;
        tabs.forEach((candidate) => {
            const selected = candidate === tab;
            candidate.setAttribute('aria-selected', String(selected));
            candidate.tabIndex = selected ? 0 : -1;
            const panel = byId(candidate.dataset.tabTarget || '');
            if (panel instanceof HTMLElement) panel.hidden = !selected;
        });
        if (focus) tab.focus();
        if (updateHistory) this.#updateUtilityTabUrl(tab, false);
    }

    synchronizeUtilityTabUrl() {
        const tab = document.querySelector('[data-utility-page] [role="tab"][data-tab-name][aria-selected="true"]');
        if (tab instanceof HTMLButtonElement) this.#updateUtilityTabUrl(tab, true);
    }

    /** @param {HTMLButtonElement} tab @param {boolean} replace */
    #updateUtilityTabUrl(tab, replace) {
        if (!tab.dataset.tabName || !tab.closest('[data-utility-page]')) return;
        const url = new URL(location.href);
        const requested = url.searchParams.get('tab');
        if (requested === tab.dataset.tabName || (replace && requested === null)) return;
        url.searchParams.set('tab', tab.dataset.tabName);
        const href = `${url.pathname}${url.search}${url.hash}`;
        if (replace) history.replaceState(history.state, '', href);
        else history.pushState({}, '', href);
    }

    /** @param {KeyboardEvent} event */
    handleTabKeyDown(event) {
        const tab = event.target instanceof Element ? event.target.closest('[data-tab-target]') : null;
        if (!(tab instanceof HTMLButtonElement)) return false;
        const tabList = tab.closest('[data-tab-list]');
        if (!(tabList instanceof HTMLElement)) return false;
        const tabs = this.#tabButtons(tabList);
        const currentIndex = tabs.indexOf(tab);
        if (currentIndex < 0) return false;
        let nextIndex = currentIndex;
        if (event.key === 'ArrowLeft' || event.key === 'ArrowUp') nextIndex = (currentIndex - 1 + tabs.length) % tabs.length;
        else if (event.key === 'ArrowRight' || event.key === 'ArrowDown') nextIndex = (currentIndex + 1) % tabs.length;
        else if (event.key === 'Home') nextIndex = 0;
        else if (event.key === 'End') nextIndex = tabs.length - 1;
        else return false;
        const next = tabs[nextIndex];
        if (!next) return false;
        event.preventDefault();
        this.activateTab(next, true);
        return true;
    }

    /** @param {HTMLElement} panel @param {boolean} isOpen */
    #setPanelAccessibility(panel, isOpen) {
        panel.toggleAttribute('inert', !isOpen);
        panel.setAttribute('aria-hidden', String(!isOpen));
    }

    /** @param {boolean} isHidden */
    #setChatAccessibility(isHidden) {
        const chat = byId('chat-fragment');
        if (!(chat instanceof HTMLElement)) return;
        chat.toggleAttribute('inert', isHidden);
        chat.setAttribute('aria-hidden', String(isHidden));
    }

    /** @param {HTMLElement} tabList */
    #tabButtons(tabList) {
        /** @type {HTMLButtonElement[]} */
        const tabs = [];
        for (const child of tabList.children) {
            if (child instanceof HTMLButtonElement && child.dataset.tabTarget) tabs.push(child);
        }
        return tabs;
    }
}
