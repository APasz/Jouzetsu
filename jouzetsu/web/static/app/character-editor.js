import { createIcon } from './icons.js';
import { isJsonObject } from './json.js';

const CHARACTER_FIELD_KINDS = {
    short_text: 'Short text',
    long_text: 'Long text',
};

/** @typedef {keyof typeof CHARACTER_FIELD_KINDS} FieldKind */
/** @typedef {{label: string, kind: FieldKind, value: string}} FieldDefinition */
/** @typedef {{name: string, profile: string}} CastMember */

/** @param {unknown} kind @returns {kind is FieldKind} */
const isFieldKind = kind => typeof kind === 'string' && Object.hasOwn(CHARACTER_FIELD_KINDS, kind);

/** @param {unknown} name */
const isCharacterName = name => typeof name === 'string' && Boolean(name.trim());

/** @param {unknown} names @returns {names is string[]} */
const isCharacterNameList = names => Array.isArray(names) && names.length > 0 && names.every(isCharacterName);

/** @param {Element | null} control */
const randomCharacterNameSuggestions = (control) => {
    if (!(control instanceof HTMLElement)) return null;
    try {
        /** @type {unknown} */
        const names = JSON.parse(control.dataset.characterRandomNames || '{}');
        return (
            isJsonObject(names)
            && isCharacterNameList(names.given_names)
            && isCharacterNameList(names.family_names)
        ) ? { given_names: names.given_names, family_names: names.family_names } : null;
    } catch {
        return null;
    }
};

/** @param {string[]} names @param {string} currentName */
const randomCharacterNamePart = (names, currentName) => {
    if (names.length === 1) return names[0];
    const currentIndex = names.indexOf(currentName);
    if (currentIndex < 0) return names[Math.floor(Math.random() * names.length)];
    const offset = 1 + Math.floor(Math.random() * (names.length - 1));
    return names[(currentIndex + offset) % names.length];
};

/** @param {string} givenName @param {string} familyName */
const characterDisplayName = (givenName, familyName) => {
    const given = givenName.trim();
    const family = familyName.trim();
    return given ? (family ? `${given} ${family}` : given) : '';
};

/** @param {HTMLElement} row @param {string} selector */
const focusInput = (row, selector) => {
    const input = row.querySelector(selector);
    if (input instanceof HTMLInputElement) input.focus();
};

const createSpellingRow = () => {
    const row = document.createElement('div');
    row.className = 'jouzetsu-spelling-row';
    row.dataset.spellingRow = 'true';
    const sourceInput = document.createElement('input');
    sourceInput.placeholder = 'color';
    sourceInput.setAttribute('aria-label', 'Source spelling');
    sourceInput.dataset.spellingSource = 'true';
    const arrow = createIcon('arrow-right', 'jouzetsu-svg-icon jouzetsu-spelling-arrow');
    const replacementInput = document.createElement('input');
    replacementInput.placeholder = 'colour';
    replacementInput.setAttribute('aria-label', 'Replacement spelling');
    replacementInput.dataset.spellingReplacement = 'true';
    const remove = document.createElement('button');
    remove.type = 'button';
    remove.className = 'jouzetsu-spelling-remove';
    remove.dataset.spellingRemove = 'true';
    remove.textContent = 'Remove';
    row.append(sourceInput, arrow, replacementInput, remove);
    return row;
};

const characterFieldId = () => {
    if (window.crypto?.randomUUID) return `field_${window.crypto.randomUUID()}`;
    return `field_${Date.now()}_${Math.random().toString(16).slice(2)}`;
};

/** @param {string} label @param {HTMLElement} control */
const field = (label, control, className = '') => {
    const wrapper = document.createElement('label');
    wrapper.className = `jouzetsu-field ${className}`.trim();
    const title = document.createElement('span');
    title.className = 'jouzetsu-field-label';
    title.textContent = label;
    wrapper.append(title, control);
    return wrapper;
};

/** @param {FieldKind} kind */
const createValueControl = (kind, value = '') => {
    const control = kind === 'long_text' ? document.createElement('textarea') : document.createElement('input');
    control.name = 'field_value';
    control.value = value;
    control.dataset.characterFieldValue = 'true';
    control.setAttribute('aria-label', 'Character field value');
    if (control instanceof HTMLInputElement) control.autocomplete = 'off';
    else control.rows = 5;
    return control;
};

/** @param {string} fieldId */
const characterFieldOptionsId = (fieldId) => `character-field-options-${fieldId}`;

/** @param {HTMLButtonElement} toggle */
const fieldMenuForToggle = (toggle) => {
    const row = toggle.closest('[data-character-field]');
    const menu = row?.querySelector('[data-character-field-menu]');
    return menu instanceof HTMLElement ? menu : null;
};

/** @param {HTMLElement} menu */
const fieldToggleForMenu = (menu) => {
    const row = menu.closest('[data-character-field]');
    const toggle = row?.querySelector('[data-character-field-menu-toggle]');
    return toggle instanceof HTMLButtonElement ? toggle : null;
};

/** @param {FieldKind} kind @param {string} label */
const createFieldKindControl = (kind, label) => {
    const control = document.createElement('select');
    control.name = 'field_kind';
    control.setAttribute('aria-label', label ? `${label} input style` : 'Character field input style');
    for (const [value, text] of Object.entries(CHARACTER_FIELD_KINDS)) {
        const option = document.createElement('option');
        option.value = value;
        option.textContent = text;
        option.selected = value === kind;
        control.append(option);
    }
    return control;
};

/** @param {string} fieldId @param {FieldKind} kind @param {string} label */
const createFieldActions = (fieldId, kind, label) => {
    const actions = document.createElement('div');
    actions.className = 'jouzetsu-character-field-actions';
    const optionsId = characterFieldOptionsId(fieldId);
    const toggle = document.createElement('button');
    toggle.type = 'button';
    toggle.className = 'jouzetsu-button jouzetsu-character-field-menu-toggle';
    toggle.title = 'Field options';
    toggle.setAttribute('aria-label', label ? `Options for ${label}` : 'Field options');
    toggle.setAttribute('aria-controls', optionsId);
    toggle.setAttribute('aria-expanded', 'false');
    toggle.dataset.characterFieldMenuToggle = 'true';
    toggle.append(createIcon('more'));
    const menu = document.createElement('div');
    menu.id = optionsId;
    menu.className = 'jouzetsu-character-field-menu';
    menu.dataset.characterFieldMenu = 'true';
    menu.hidden = true;
    const remove = document.createElement('button');
    remove.type = 'button';
    remove.className = 'jouzetsu-button jouzetsu-button-muted';
    remove.dataset.characterRemoveField = 'true';
    remove.textContent = 'Remove field';
    menu.append(field('Input style', createFieldKindControl(kind, label)), remove);
    actions.append(toggle, menu);
    return actions;
};

/** @param {FieldDefinition} [definition] */
const createFieldRow = (definition) => {
    const row = document.createElement('div');
    row.className = 'jouzetsu-character-field-row';
    row.dataset.characterField = 'true';
    const fieldId = characterFieldId();
    const labelText = definition?.label ?? '';
    const kind = definition?.kind ?? 'short_text';
    const id = document.createElement('input');
    id.type = 'hidden';
    id.name = 'field_id';
    id.value = fieldId;
    const label = document.createElement('input');
    label.name = 'field_label';
    label.autocomplete = 'off';
    label.required = true;
    label.value = labelText;
    label.setAttribute('aria-label', 'Character field label');
    label.dataset.characterFieldLabel = 'true';
    const value = createValueControl(kind, definition?.value);
    value.setAttribute('aria-label', labelText ? `${labelText} value` : 'Character field value');
    row.append(
        id,
        field('Field', label, 'jouzetsu-character-field-name'),
        field('Value', value, 'jouzetsu-character-field-value'),
        createFieldActions(fieldId, kind, labelText),
    );
    return row;
};

/** @param {unknown} candidate @returns {candidate is FieldDefinition} */
const isFieldDefinition = candidate => (
    isJsonObject(candidate)
    && typeof candidate.label === 'string'
    && isFieldKind(candidate.kind)
    && typeof candidate.value === 'string'
);

/** @param {HTMLElement} control */
const presetFields = (control) => {
    try {
        /** @type {unknown} */
        const parsed = JSON.parse(control.dataset.characterPresetFields || '[]');
        return Array.isArray(parsed) ? parsed.filter(isFieldDefinition) : [];
    } catch {
        return [];
    }
};

/** @param {string} value */
const normalizedFieldLabel = (value) => value.trim().toLowerCase();

/** @param {HTMLElement} fields @param {FieldDefinition[]} definitions */
const addPresetRows = (fields, definitions) => {
    /** @type {Set<string>} */
    const labels = new Set();
    for (const control of fields.querySelectorAll('input[name="field_label"]')) {
        if (control instanceof HTMLInputElement) labels.add(normalizedFieldLabel(control.value));
    }
    /** @type {HTMLDivElement | null} */
    let firstRow = null;
    for (const definition of definitions) {
        const label = normalizedFieldLabel(definition.label);
        if (!label || labels.has(label)) continue;
        const row = createFieldRow(definition);
        fields.append(row);
        labels.add(label);
        firstRow ??= row;
    }
    return firstRow;
};

/** @param {HTMLFormElement} form @param {string} primaryName @param {string} primaryProfile */
const selectedCastProfiles = (form, primaryName, primaryProfile) => {
    /** @type {[CastMember, ...CastMember[]]} */
    const members = [{ name: primaryName, profile: primaryProfile }];
    form.querySelectorAll('[data-character-cast-member]:checked').forEach((control) => {
        if (!(control instanceof HTMLInputElement)) return;
        const name = control.dataset.characterCastMemberName;
        const profile = control.dataset.characterCastMemberProfile;
        if (name === undefined || profile === undefined) return;
        members.push({ name, profile });
    });
    return members;
};

/**
 * @param {ReturnType<typeof selectedCastProfiles>} members
 * @param {string} profileHeading
 * @param {string} castHeading
 * @param {string} memberTemplate
 */
const compiledCastProfiles = (members, profileHeading, castHeading, memberTemplate) => {
    if (members.length === 1) return `${profileHeading}\n${members[0].profile}`;
    const memberBlocks = members.map(({ name, profile }) => (
        `${memberTemplate.replace('{name}', () => name)}\n${profileHeading}\n${profile}`
    ));
    return `${castHeading}\n\n${memberBlocks.join('\n\n')}`;
};

export class CharacterEditorController {
    #dirty = false;
    #submitting = false;
    #refreshPending = false;

    initialize() {
        document.querySelectorAll('[data-character-editor-form]').forEach((form) => {
            if (!(form instanceof HTMLFormElement)) return;
            this.#syncPromptMode(form);
            this.#syncPromptPreview(form);
        });
        this.#syncResponsiveState();
    }

    handleViewportChange() {
        this.#syncResponsiveState();
    }

    /** @param {Element} target */
    handleClick(target) {
        if (!(target instanceof Element)) return false;
        if (!target.closest('[data-character-field-menu], [data-character-field-menu-toggle]')) {
            this.#closeFieldMenus();
        }
        const button = target.closest('button');
        if (button instanceof HTMLButtonElement && button.matches('[data-character-field-menu-toggle]')) {
            this.#toggleFieldMenu(button);
            return true;
        }
        if (button instanceof HTMLButtonElement && button.matches('[data-character-library-toggle]')) {
            this.#toggleCharacterLibrary(button);
            return true;
        }
        if (button instanceof HTMLButtonElement && button.matches('[data-character-preset-toggle]')) {
            this.#togglePresetEditor(button);
            return true;
        }
        if (button instanceof HTMLButtonElement && button.matches('[data-character-randomize-name-part]')) {
            const namePart = button.dataset.characterRandomizeNamePart;
            const isGivenName = namePart === 'given_name';
            if (!isGivenName && namePart !== 'family_name') return true;
            const form = button.closest('[data-character-editor-form]');
            const input = form?.querySelector(`input[name="${namePart}"]`);
            const nameControl = button.closest('[data-character-name-control]');
            if (
                !(form instanceof HTMLFormElement)
                || !(input instanceof HTMLInputElement)
            ) return true;
            const suggestions = randomCharacterNameSuggestions(nameControl);
            if (!suggestions) return true;
            const names = isGivenName
                ? suggestions.given_names
                : suggestions.family_names;
            const nextName = randomCharacterNamePart(names, input.value.trim());
            if (!nextName) return true;
            input.value = nextName;
            this.markDirty();
            this.#syncPromptPreview(form);
            input.focus();
            input.select();
            return true;
        }
        if (button instanceof HTMLButtonElement && button.matches('[data-character-add-field]')) {
            const fields = button.closest('[data-character-fields-editor]')?.querySelector('[data-character-fields]');
            if (!(fields instanceof HTMLElement)) return true;
            const row = createFieldRow();
            fields.append(row);
            this.markDirty();
            this.#syncPromptPreview(button.closest('[data-character-editor-form]'));
            focusInput(row, 'input[name="field_label"]');
            return true;
        }
        if (button instanceof HTMLButtonElement && button.matches('[data-character-apply-presets]')) {
            this.#applyPresets(button);
            return true;
        }
        const removeField = target.closest('[data-character-remove-field]');
        if (removeField) {
            const row = removeField.closest('[data-character-field]');
            const form = row?.closest('[data-character-editor-form]');
            row?.remove();
            this.markDirty();
            this.#syncPromptPreview(form);
            return true;
        }
        const spellingAdd = target.closest('[data-spelling-add]');
        if (spellingAdd) {
            const rows = spellingAdd.closest('[data-spelling-editor]')?.querySelector('[data-spelling-rows]');
            if (!(rows instanceof HTMLElement)) return true;
            const row = createSpellingRow();
            rows.append(row);
            focusInput(row, '[data-spelling-source]');
            return true;
        }
        const spellingRemove = target.closest('[data-spelling-remove]');
        if (spellingRemove) {
            const editor = spellingRemove.closest('[data-spelling-editor]');
            spellingRemove.closest('[data-spelling-row]')?.remove();
            if (editor instanceof HTMLElement) this.syncSpellingEditor(editor);
            return true;
        }
        return false;
    }

    /** @param {Element} target */
    handleInput(target) {
        if (!(target instanceof Element)) return;
        if (target instanceof HTMLTextAreaElement && target.matches('[data-character-custom-prompt-input]')) {
            target.setCustomValidity('');
        }
        const form = target.closest('[data-character-editor-form]');
        if (form instanceof HTMLFormElement) {
            this.markDirty();
            this.#syncPromptPreview(form);
        }
        const editor = target.closest('[data-spelling-editor]');
        if (editor instanceof HTMLElement) this.syncSpellingEditor(editor);
    }

    /** @param {Element} target */
    handleChange(target) {
        if (!(target instanceof Element)) return;
        const form = target.closest('[data-character-editor-form]');
        if (form instanceof HTMLFormElement) {
            this.markDirty();
            this.#syncPromptMode(form);
        }
        const style = target.closest('select[name="field_kind"]');
        if (style instanceof HTMLSelectElement) this.#syncFieldValueControl(style.closest('[data-character-field]'));
        if (form instanceof HTMLFormElement) this.#syncPromptPreview(form);
    }

    /** @param {KeyboardEvent} event */
    handleKeyDown(event) {
        if (event.key !== 'Escape') return false;
        const menu = document.querySelector('[data-character-field-menu]:not([hidden])');
        if (!(menu instanceof HTMLElement)) return false;
        const toggle = fieldToggleForMenu(menu);
        menu.hidden = true;
        if (toggle instanceof HTMLButtonElement) {
            toggle.setAttribute('aria-expanded', 'false');
            toggle.focus();
        }
        event.preventDefault();
        return true;
    }

    /** @param {HTMLFormElement} form @param {HTMLElement | null} submitter */
    validateForm(form, submitter) {
        if (!this.#validateCustomInstruction(form, submitter)) return false;
        const editor = form.querySelector('[data-spelling-editor]');
        if (editor instanceof HTMLElement && !this.syncSpellingEditor(editor)) {
            const details = editor.closest('details');
            if (details instanceof HTMLDetailsElement) details.open = true;
            focusInput(editor, 'input.is-invalid');
            return false;
        }
        return true;
    }

    /** @param {HTMLFormElement} form */
    beginSubmit(form) {
        if (form.matches('[data-character-editor-form]')) {
            this.#dirty = false;
            this.#submitting = true;
        }
    }

    markDirty() {
        this.#dirty = true;
    }

    /** @param {(message: string, isError: boolean) => void} announce */
    refreshIfNeeded(announce) {
        if (!document.querySelector('[data-character-workspace="true"]')) return false;
        if (this.#submitting) return true;
        if (this.#dirty) {
            announce('A character changed elsewhere. Reload before saving your edits.', true);
            return true;
        }
        if (!this.#refreshPending) {
            this.#refreshPending = true;
            window.location.reload();
        }
        return true;
    }

    /** @param {HTMLElement} editor */
    syncSpellingEditor(editor) {
        const serialized = editor.querySelector('[data-spelling-serialized]');
        const validation = editor.querySelector('[data-spelling-validation]');
        if (!(serialized instanceof HTMLTextAreaElement) || !(validation instanceof HTMLElement)) return true;
        /** @type {Set<string>} */
        const sources = new Set();
        /** @type {string[]} */
        const lines = [];
        let error = '';
        editor.querySelectorAll('[data-spelling-row]').forEach((row) => {
            const source = row.querySelector('[data-spelling-source]');
            const replacement = row.querySelector('[data-spelling-replacement]');
            if (!(source instanceof HTMLInputElement) || !(replacement instanceof HTMLInputElement)) return;
            source.classList.remove('is-invalid');
            replacement.classList.remove('is-invalid');
            const sourceText = source.value.trim();
            const replacementText = replacement.value.trim();
            if (!sourceText && !replacementText) return;
            if (!sourceText || !replacementText || /\s/.test(sourceText) || /\s/.test(replacementText)) {
                error = 'Each replacement needs two single-word values.';
                source.classList.add('is-invalid');
                replacement.classList.add('is-invalid');
                return;
            }
            const sourceKey = sourceText.toLocaleLowerCase();
            if (sources.has(sourceKey)) {
                error = `Duplicate source: ${sourceText}`;
                source.classList.add('is-invalid');
                return;
            }
            sources.add(sourceKey);
            lines.push(`${sourceText}\t${replacementText}`);
        });
        validation.textContent = error;
        validation.classList.toggle('is-error', Boolean(error));
        if (error) return false;
        serialized.value = lines.join('\n');
        return true;
    }

    /** @param {Element | null | undefined} form */
    #syncPromptPreview(form) {
        if (!(form instanceof HTMLFormElement)) return;
        const editor = form.closest('.jouzetsu-character-editor');
        const preview = editor?.querySelector('[data-character-prompt-preview]');
        const givenName = form.querySelector('input[name="given_name"]');
        const familyName = form.querySelector('input[name="family_name"]');
        if (
            !(preview instanceof HTMLElement)
            || !(givenName instanceof HTMLInputElement)
            || !(familyName instanceof HTMLInputElement)
        ) return;
        const nameTemplate = preview.dataset.characterPromptNameTemplate;
        const profileHeading = preview.dataset.characterPromptProfileHeading;
        const emptyProfile = preview.dataset.characterPromptEmptyProfile;
        const closing = preview.dataset.characterPromptClosing;
        const castIntro = preview.dataset.characterPromptCastIntro;
        const castHeading = preview.dataset.characterPromptCastHeading;
        const castMemberTemplate = preview.dataset.characterPromptCastMemberTemplate;
        const castClosing = preview.dataset.characterPromptCastClosing;
        const assistantNameTemplate = preview.dataset.characterPromptAssistantNameTemplate;
        const assistantCastIntro = preview.dataset.characterPromptAssistantCastIntro;
        const assistantClosing = preview.dataset.characterPromptAssistantClosing;
        const storyNameTemplate = preview.dataset.characterPromptStoryNameTemplate;
        const storyCastIntro = preview.dataset.characterPromptStoryCastIntro;
        const storyDirectionHeading = preview.dataset.characterPromptStoryDirectionHeading;
        const storyClosing = preview.dataset.characterPromptStoryClosing;
        const customEmpty = preview.dataset.characterPromptCustomEmpty;
        const mode = form.querySelector('[data-character-prompt-mode]');
        if (
            !nameTemplate
            || !profileHeading
            || !emptyProfile
            || !closing
            || !castIntro
            || !castHeading
            || !castMemberTemplate
            || !castClosing
            || !assistantNameTemplate
            || !assistantCastIntro
            || !assistantClosing
            || !storyNameTemplate
            || !storyCastIntro
            || !storyDirectionHeading
            || !storyClosing
            || !customEmpty
            || !(mode instanceof HTMLSelectElement)
        ) return;
        /** @type {string[]} */
        const lines = [];
        form.querySelectorAll('[data-character-field]').forEach((row) => {
            const label = row.querySelector('[data-character-field-label]');
            const value = row.querySelector('[data-character-field-value]');
            if (!(label instanceof HTMLInputElement)) return;
            if (!(value instanceof HTMLInputElement || value instanceof HTMLTextAreaElement)) return;
            const labelText = label.value.trim();
            const valueText = value.value.trim();
            if (labelText && valueText) lines.push(`${labelText}: ${valueText}`);
            const menuToggle = row.querySelector('[data-character-field-menu-toggle]');
            if (menuToggle instanceof HTMLButtonElement) {
                menuToggle.setAttribute('aria-label', labelText ? `Options for ${labelText}` : 'Field options');
            }
        });
        const profile = lines.length ? lines.join('\n') : emptyProfile;
        const primaryName = characterDisplayName(givenName.value, familyName.value);
        const castProfiles = selectedCastProfiles(form, primaryName, profile);
        const profiles = compiledCastProfiles(
            castProfiles,
            profileHeading,
            castHeading,
            castMemberTemplate,
        );
        const hasCast = castProfiles.length > 1;
        if (mode.value === mode.dataset.characterPromptModeAssistant) {
            const assistantIntro = hasCast
                ? assistantCastIntro
                : assistantNameTemplate.replace('{name}', () => primaryName);
            preview.textContent = `${assistantIntro}\n\n${profiles}\n\n${assistantClosing}`;
            return;
        }
        if (mode.value === mode.dataset.characterPromptModeStory) {
            const storyDirectionInput = form.querySelector('[data-character-story-direction-input]');
            const storyDirection = storyDirectionInput instanceof HTMLTextAreaElement
                ? storyDirectionInput.value.trim()
                : '';
            const storyIntro = hasCast
                ? storyCastIntro
                : storyNameTemplate.replace('{name}', () => primaryName);
            const directionBlock = storyDirection
                ? `${storyDirectionHeading}\n${storyDirection}\n\n`
                : '';
            preview.textContent = `${storyIntro}\n\n${directionBlock}${profiles}\n\n${storyClosing}`;
            return;
        }
        if (mode.value === mode.dataset.characterPromptModeCustom) {
            const customInput = form.querySelector('[data-character-custom-prompt-input]');
            const customInstruction = customInput instanceof HTMLTextAreaElement ? customInput.value.trim() : '';
            preview.textContent = `${customInstruction || customEmpty}\n\n${profiles}`;
            return;
        }
        if (!hasCast) {
            preview.textContent = `${nameTemplate.replace('{name}', () => primaryName)}\n\n${profiles}\n\n${closing}`;
            return;
        }
        preview.textContent = `${castIntro}\n\n${profiles}\n\n${castClosing}`;
    }

    /** @param {HTMLFormElement} form */
    #syncPromptMode(form) {
        if (!(form instanceof HTMLFormElement)) return;
        const mode = form.querySelector('[data-character-prompt-mode]');
        const customPrompt = form.querySelector('[data-character-custom-prompt]');
        const customInput = form.querySelector('[data-character-custom-prompt-input]');
        const storyDirection = form.querySelector('[data-character-story-direction]');
        if (
            !(mode instanceof HTMLSelectElement)
            || !(customPrompt instanceof HTMLElement)
            || !(customInput instanceof HTMLTextAreaElement)
            || !(storyDirection instanceof HTMLElement)
        ) return;
        const isCustom = mode.value === mode.dataset.characterPromptModeCustom;
        const isStory = mode.value === mode.dataset.characterPromptModeStory;
        customPrompt.hidden = !isCustom;
        storyDirection.hidden = !isStory;
        customInput.required = false;
        if (!isCustom) customInput.setCustomValidity('');
    }

    /** @param {HTMLFormElement} form @param {HTMLElement | null} submitter */
    #validateCustomInstruction(form, submitter) {
        const mode = form.querySelector('[data-character-prompt-mode]');
        const customInput = form.querySelector('[data-character-custom-prompt-input]');
        if (!(mode instanceof HTMLSelectElement) || !(customInput instanceof HTMLTextAreaElement)) {
            return true;
        }
        customInput.setCustomValidity('');
        const startingChat = (
            submitter instanceof HTMLButtonElement
            && submitter.dataset.characterStartChat === 'true'
        );
        const isMissingCustomInstruction = (
            startingChat
            && mode.value === mode.dataset.characterPromptModeCustom
            && !customInput.value.trim()
        );
        if (!isMissingCustomInstruction) return true;
        customInput.setCustomValidity('Enter a custom instruction before starting this chat.');
        customInput.reportValidity();
        return false;
    }

    /** @param {HTMLButtonElement} toggle */
    #toggleFieldMenu(toggle) {
        const menu = fieldMenuForToggle(toggle);
        if (!menu) return;
        const shouldOpen = menu.hidden;
        this.#closeFieldMenus(menu);
        menu.hidden = !shouldOpen;
        toggle.setAttribute('aria-expanded', String(shouldOpen));
        if (shouldOpen) {
            window.requestAnimationFrame(() => {
                const style = menu.querySelector('select');
                if (!menu.hidden && style instanceof HTMLSelectElement) style.focus();
            });
        }
    }

    /** @param {HTMLElement | null} [exceptMenu] */
    #closeFieldMenus(exceptMenu = null) {
        document.querySelectorAll('[data-character-field-menu]').forEach((menu) => {
            if (!(menu instanceof HTMLElement) || menu === exceptMenu) return;
            menu.hidden = true;
            fieldToggleForMenu(menu)?.setAttribute('aria-expanded', 'false');
        });
    }

    /** @param {HTMLButtonElement} toggle */
    #toggleCharacterLibrary(toggle) {
        const library = toggle.closest('[data-character-library]');
        if (!(library instanceof HTMLElement)) return;
        this.#setCharacterLibraryCollapsed(
            library,
            !library.classList.contains('is-collapsed'),
        );
        library.dataset.characterLibraryMobileReady = 'true';
    }

    /** @param {HTMLElement} library @param {boolean} collapsed */
    #setCharacterLibraryCollapsed(library, collapsed) {
        library.classList.toggle('is-collapsed', collapsed);
        const toggle = library.querySelector('[data-character-library-toggle]');
        if (toggle instanceof HTMLButtonElement) toggle.setAttribute('aria-expanded', String(!collapsed));
    }

    /** @param {HTMLButtonElement} toggle */
    #togglePresetEditor(toggle) {
        const editor = toggle.closest('[data-character-preset-editor]');
        const controls = editor?.querySelector('[data-character-preset-controls]');
        if (!(editor instanceof HTMLElement) || !(controls instanceof HTMLElement)) return;
        this.#setPresetEditorCollapsed(editor, !controls.hidden);
        editor.dataset.characterPresetMobileReady = 'true';
    }

    /** @param {HTMLElement} editor @param {boolean} collapsed */
    #setPresetEditorCollapsed(editor, collapsed) {
        const controls = editor.querySelector('[data-character-preset-controls]');
        const toggle = editor.querySelector('[data-character-preset-toggle]');
        if (!(controls instanceof HTMLElement)) return;
        controls.hidden = collapsed;
        editor.classList.toggle('is-collapsed', collapsed);
        if (toggle instanceof HTMLButtonElement) {
            toggle.textContent = collapsed ? 'Show templates' : 'Hide templates';
            toggle.setAttribute('aria-expanded', String(!collapsed));
        }
    }

    #syncResponsiveState() {
        const isNarrow = window.matchMedia('(max-width: 640px)').matches;
        document.querySelectorAll('[data-character-library]').forEach((library) => {
            if (!(library instanceof HTMLElement)) return;
            if (!isNarrow) {
                this.#setCharacterLibraryCollapsed(library, false);
                delete library.dataset.characterLibraryMobileReady;
            } else if (!library.dataset.characterLibraryMobileReady) {
                this.#setCharacterLibraryCollapsed(library, true);
                library.dataset.characterLibraryMobileReady = 'true';
            }
        });
        document.querySelectorAll('[data-character-preset-editor]').forEach((editor) => {
            if (!(editor instanceof HTMLElement)) return;
            if (!isNarrow) {
                this.#setPresetEditorCollapsed(editor, false);
                delete editor.dataset.characterPresetMobileReady;
                return;
            }
            if (editor.dataset.characterPresetMobileReady) return;
            const fields = editor.closest('[data-character-editor-form]')?.querySelector('[data-character-fields]');
            this.#setPresetEditorCollapsed(
                editor,
                fields instanceof HTMLElement && fields.childElementCount > 0,
            );
            editor.dataset.characterPresetMobileReady = 'true';
        });
    }

    /** @param {HTMLButtonElement} button */
    #applyPresets(button) {
        const editor = button.closest('[data-character-preset-editor]');
        const form = button.closest('[data-character-editor-form]');
        const fields = form?.querySelector('[data-character-fields]');
        const base = editor?.querySelector('[data-character-base-preset]');
        if (!(editor instanceof HTMLElement) || !(form instanceof HTMLFormElement)
            || !(fields instanceof HTMLElement) || !(base instanceof HTMLSelectElement)) return;
        const selectedBase = base.selectedOptions.item(0);
        const definitions = selectedBase && base.value ? presetFields(selectedBase) : [];
        for (const control of editor.querySelectorAll('[data-character-extra-preset]:checked')) {
            if (control instanceof HTMLInputElement) definitions.push(...presetFields(control));
        }
        const firstRow = addPresetRows(fields, definitions);
        this.markDirty();
        this.#syncPromptPreview(form);
        if (!firstRow) return;
        if (window.matchMedia('(max-width: 640px)').matches) {
            this.#setPresetEditorCollapsed(editor, true);
        }
        const firstLabel = firstRow.querySelector('input[name="field_label"]');
        if (firstLabel instanceof HTMLInputElement) {
            window.requestAnimationFrame(() => {
                firstLabel.scrollIntoView({ block: 'nearest' });
                firstLabel.focus();
            });
        }
    }

    /** @param {Element | null} row */
    #syncFieldValueControl(row) {
        if (!(row instanceof HTMLElement)) return;
        const style = row.querySelector('select[name="field_kind"]');
        const current = row.querySelector('[data-character-field-value]');
        if (!(style instanceof HTMLSelectElement) || !(current instanceof HTMLInputElement || current instanceof HTMLTextAreaElement)) return;
        if (!isFieldKind(style.value)) throw new Error('Unsupported character field style');
        if ((style.value === 'long_text') === (current instanceof HTMLTextAreaElement)) return;
        const label = row.querySelector('[data-character-field-label]');
        const value = createValueControl(style.value, current.value);
        if (label instanceof HTMLInputElement && label.value.trim()) {
            value.setAttribute('aria-label', `${label.value.trim()} value`);
        }
        current.replaceWith(value);
    }
}
