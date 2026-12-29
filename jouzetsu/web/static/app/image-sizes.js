// @ts-check

/** @typedef {{width: number, height: number}} Size */
/** @typedef {{min: number, max: number, step: number}} Range */
/** @typedef {{width: Range, height: Range}} Grid */

// Use ComfyUI's ImageScaleToTotalPixels convention throughout the picker.
export const PIXELS_PER_MP = 1024 ** 2;
export const MEGAPIXELS = [0.5, 1, 1.5, 2, 3, 4];

/** @param {unknown} value @returns {value is number} */
export const isDimension = value => typeof value === 'number' && Number.isSafeInteger(value) && value > 0;

/** @param {number} width @param {number} height @returns {Size} */
export const size = (width, height) => ({ width, height });
/** @param {Size} value */
export const swap = value => size(value.height, value.width);
/** @param {Size} value */
export const area = value => value.width * value.height;
/** @param {Size} value */
export const ratio = value => value.width / value.height;

/** @param {Size[]} sizes */
const bothOrientations = sizes => sizes.flatMap(value =>
    value.width === value.height ? [value] : [value, swap(value)]);

export const QUICK_RATIOS = [size(1, 1), size(4, 3), size(3, 2), size(16, 9)];
export const RATIOS = bothOrientations([
    ...QUICK_RATIOS, size(5, 4), size(16, 10), size(2, 1), size(21, 9),
].sort((a, b) => ratio(a) - ratio(b)));

// Each landscape entry also supplies the corresponding portrait preset.
export const SIZES = [
    size(512, 512), size(768, 768), size(1024, 1024), size(1536, 1536), size(2048, 2048),
    size(1024, 768), size(1152, 896), size(1216, 832), size(1280, 720), size(1344, 768),
    size(1536, 1024), size(1920, 1080), size(2560, 1440), size(3840, 2160),
];

const commonSizes = bothOrientations(SIZES);
const COMMON_AREA_TOLERANCE = 0.05;
const COMMON_RATIO_TOLERANCE = 0.01;

/** @param {number} value */
const places = value => {
    const [mantissa = '', exponent = '0'] = value.toString().split('e');
    return Math.max(0, (mantissa.split('.')[1]?.length ?? 0) - Number(exponent));
};

/** @param {number} value @param {number} shift */
const shiftDecimal = (value, shift) => {
    const [digits, exponent = '0'] = value.toString().split('e');
    return Number(`${digits}e${Number(exponent) + shift}`);
};

/** @param {number} value @param {number} min @param {number} step @param {typeof Math.round} round */
const align = (value, min, step, round) => {
    if (Number.isInteger(min) && Number.isInteger(step)) return min + round((value - min) / step) * step;
    // Subtract the base in integer step units. For example, (1.025 - 1) / 0.05 falls just short of 0.5.
    const precision = Math.max(places(min), places(step));
    const base = shiftDecimal(min, precision);
    const increment = shiftDecimal(step, precision);
    const index = round((shiftDecimal(value, precision) - base) / increment);
    return shiftDecimal(base + index * increment, -precision);
};

/** A workflow's upper bound need not be on the step grid.
 * @param {number} min @param {number} max @param {number} step @returns {Range}
 */
export const range = (min, max, step) => ({ min, max: align(max, min, step, Math.floor), step });

/** @param {number} value @param {Range} range */
export const snap = (value, { min, max, step }) => align(Math.max(min, Math.min(max, value)), min, step, Math.round);

/** ImageScaleToTotalPixels rounds each axis independently with Python's round-to-even.
 * @param {Size} source @param {number} pixels @param {number} step
 */
export const scaleSource = (source, pixels, step) => {
    const factor = Math.sqrt(pixels / area(source));
    /** @param {number} length */
    const axis = length => {
        const units = length * factor / step;
        const nearest = Math.round(units);
        return (nearest % 2 && nearest - units === 0.5 ? nearest - 1 : nearest) * step;
    };
    return size(axis(source.width), axis(source.height));
};

/** @param {Size} value @param {Grid} grid */
export const fit = (value, grid) => size(snap(value.width, grid.width), snap(value.height, grid.height));

/** @param {Size} value @param {Grid} grid */
export const inBounds = (value, { width, height }) =>
    value.width >= width.min && value.width <= width.max && value.height >= height.min && value.height <= height.max;

/** @param {number} aspect @param {Grid} grid */
export const supportsRatio = (aspect, { width, height }) =>
    aspect >= width.min / height.max && aspect <= width.max / height.min;

/** Keep the edited axis exact, constraining each length by the other axis before snapping.
 * @param {Size} target @param {number} length @param {Grid} grid @param {keyof Size} [anchor]
 */
export const fitRatio = (target, length, grid, anchor = 'height') => {
    const { width, height } = grid;
    // Multiply first so a rational target such as 21:9 cannot move a half-step just below the midpoint.
    const { width: x, height: y } = target;
    const w = anchor === 'width' ? length : length * x / y;
    const h = anchor === 'height' ? length : length * y / x;
    return size(
        snap(Math.max(height.min * x / y, Math.min(height.max * x / y, w)), width),
        snap(Math.max(width.min * y / x, Math.min(width.max * y / x, h)), height),
    );
};

/** @param {Size} target @param {number} pixels @param {Grid} grid @param {boolean} [preferCommon] */
export const scale = (target, pixels, grid, preferCommon = true) => {
    const aspect = ratio(target);
    const h = Math.sqrt(pixels / aspect);
    if (preferCommon) {
        const common = commonSizes.find(candidate =>
            Math.abs(area(candidate) / pixels - 1) <= COMMON_AREA_TOLERANCE &&
            Math.abs(ratio(candidate) / aspect - 1) <= COMMON_RATIO_TOLERANCE && inBounds(candidate, grid));
        if (common) return fit(common, grid);
    }
    const nearest = fitRatio(target, h, grid);
    // Prefer an exact ratio when one adjacent step avoids a crop for almost the same area.
    if (ratio(nearest) !== aspect) {
        for (const height of [nearest.width / aspect, nearest.height]) {
            const aligned = fitRatio(target, height, grid);
            if (ratio(aligned) === aspect && Math.abs(area(aligned) / pixels - 1) <= COMMON_AREA_TOLERANCE
                && Math.abs(aligned.width - nearest.width) <= grid.width.step
                && Math.abs(aligned.height - nearest.height) <= grid.height.step) return aligned;
        }
    }
    return nearest;
};

/** @param {string} text @param {'size' | 'ratio'} kind @returns {Size | null} */
export const parsePair = (text, kind) => {
    const match = /^\s*(\d+)\s*([×xX:])\s*(\d+)\s*$/.exec(text);
    if (!match || (match[2] === ':') !== (kind === 'ratio')) return null;
    const width = Number(match[1]);
    const height = Number(match[3]);
    return isDimension(width) && isDimension(height) ? size(width, height) : null;
};

/** @param {Size} value */
export const formatSize = ({ width, height }) => `${width} × ${height}`;

/** @param {Size} value */
export const formatRatio = value => {
    const aspect = ratio(value);
    const known = RATIOS.find(item => ratio(item) === aspect);
    if (known) return `${known.width}:${known.height}`;
    let { width, height } = value;
    while (height) [width, height] = [height, width % height];
    return `${value.width / width}:${value.height / width}`;
};
