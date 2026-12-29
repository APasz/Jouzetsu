/** @param {unknown} value @returns {value is Record<string, unknown>} */
export const isJsonObject = value => typeof value === 'object' && value !== null && !Array.isArray(value);

/** @param {unknown} value @returns {value is number} */
export const isNonNegativeInteger = value => typeof value === 'number' && Number.isSafeInteger(value) && value >= 0;
