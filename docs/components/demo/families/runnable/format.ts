const WIDTH = 72;
const MAX_ITEMS = 100;
const MAX_ROWS = 20;
const MAX_DEPTH = 5;
const MAX_VALUES = 4000;
const MAX_STRING = 10_000;
const IDENTIFIER = /^[A-Za-z_$][\w$]*$/;

export type FormatOptions = {
  /** The public name of a class or function. The bundled library has shortened its own names. */
  nameOf?(value: Function): string | undefined;
};

/** Six significant digits, more for a large number, so that 0.1 + 0.2 reads 0.3. */
export function formatNumber(value: number): string {
  if (value === 0) return '0';
  if (!Number.isFinite(value) || Number.isInteger(value)) return String(value);
  if (Math.abs(value) < 1e-4) {
    const [mantissa, exponent] = value.toExponential(5).split('e');
    return `${Number(mantissa)}e${exponent}`;
  }
  const integerDigits = Math.max(0, Math.floor(Math.log10(Math.abs(value))) + 1);
  return String(Number(value.toPrecision(Math.min(15, Math.max(6, integerDigits + 2)))));
}

const quote = (text: string) => `'${text.replace(/\\/g, '\\\\').replace(/'/g, "\\'").replace(/\n/g, '\\n')}'`;
const more = (count: number, unit = 'more') => `... ${count} ${unit}`;

function isMatrix(value: unknown[]): value is number[][] {
  const width = Array.isArray(value[0]) ? value[0].length : 0;
  return value.length > 1 && width > 0
    && value.every(row => Array.isArray(row) && row.length === width && row.every(cell => typeof cell === 'number'));
}

/** One line per row with aligned columns. */
function formatMatrix(matrix: number[][]): string {
  const rows = matrix.slice(0, MAX_ROWS).map(row => row.slice(0, MAX_ITEMS / 5));
  const cells = rows.flat();
  let text = rows.map(row => row.map(formatNumber));
  // Common decimals line up better, unless they would turn a small value into zero.
  if (cells.every(cell => cell === 0 || (Math.abs(cell) >= 1e-3 && Math.abs(cell) < 1e15))) {
    const decimals = Math.min(4, Math.max(...text.flat().map(cell => cell.split('.')[1]?.length ?? 0)));
    text = rows.map(row => row.map(cell => (cell === 0 ? 0 : cell).toFixed(decimals)));
  }
  const widths = text[0].map((_, column) => Math.max(...text.map(row => row[column].length)));
  const hidden = matrix[0].length - rows[0].length;
  const lines = text.map(row => {
    const line = row.map((cell, column) => cell.padStart(widths[column])).join(', ');
    return `[${line}${hidden ? `, ${more(hidden)}` : ''}]`;
  });
  if (matrix.length > rows.length) lines.push(more(matrix.length - rows.length, 'more rows'));
  return `[${lines.join(',\n ')}]`;
}

/** Fills lines up to the width, like numpy does for a long vector. */
function wrap(items: string[]): string {
  const lines = [''];
  items.forEach((item, index) => {
    const part = index < items.length - 1 ? `${item},` : item;
    const last = lines[lines.length - 1];
    if (last && last.length + part.length + 1 > WIDTH) lines.push(part);
    else lines[lines.length - 1] = last ? `${last} ${part}` : part;
  });
  return `[${lines.join('\n ')}]`;
}

function block(open: string, items: string[], close: string, space: string): string {
  if (!items.length) return open + close;
  const inline = `${open}${space}${items.join(', ')}${space}${close}`;
  if (inline.length <= WIDTH && !inline.includes('\n')) return inline;
  return `${open}\n${items.map(item => `  ${item.replace(/\n/g, '\n  ')}`).join(',\n')}\n${close}`;
}

export function formatValue(value: unknown, { nameOf }: FormatOptions = {}): string {
  const ancestors: object[] = [];
  let budget = MAX_VALUES;

  const functionName = (fn: Function) => nameOf?.(fn) ?? fn.name;

  function list(values: ArrayLike<unknown>, prefix = ''): string {
    if (Array.isArray(values) && isMatrix(values)) {
      budget -= Math.min(values.length, MAX_ROWS) * Math.min(values[0].length, MAX_ITEMS / 5);
      return prefix + formatMatrix(values);
    }
    const shown = Array.from({ length: Math.min(values.length, MAX_ITEMS) }, (_, index) => values[index]);
    const items = shown.map(item => visit(item));
    if (values.length > shown.length) items.push(more(values.length - shown.length));
    const flat = shown.every(item => item === null || typeof item !== 'object');
    return prefix + (flat ? wrap(items) : block('[', items, ']', ''));
  }

  function entries(pairs: Iterable<readonly [string, () => unknown]>, size: number, prefix: string): string {
    const items: string[] = [];
    for (const [key, read] of pairs) {
      if (items.length === MAX_ITEMS) {
        items.push(more(size - items.length));
        break;
      }
      let text: string;
      try {
        text = visit(read());
      } catch (error) {
        text = `[Throws ${error instanceof Error ? error.message : 'an error'}]`;
      }
      // The following lines of a matrix or a long list stay under its first line.
      items.push(key + (/^\[[^\n]/.test(text) ? text.replace(/\n/g, `\n${' '.repeat(key.length)}`) : text));
    }
    return block(prefix + '{', items, '}', ' ');
  }

  function visitObject(object: object): string {
    if (object instanceof Date) return Number.isNaN(object.getTime()) ? 'Invalid Date' : object.toISOString();
    if (object instanceof RegExp) return String(object);
    if (object instanceof Error) return `${object.name}: ${object.message}`;
    if (Array.isArray(object)) return list(object);
    const constructor: unknown = Object.getPrototypeOf(object)?.constructor;
    const name = typeof constructor === 'function' && constructor !== Object ? functionName(constructor) : '';
    if (ArrayBuffer.isView(object) && 'length' in object) {
      return list(object as unknown as ArrayLike<unknown>, `${name}(${object.length}) `);
    }
    if (object instanceof Set) return `Set(${object.size}) ` + list([...object]);
    if (object instanceof Map) {
      return entries([...object].map(([key, item]) => [`${visit(key)} => `, () => item] as const), object.size, `Map(${object.size}) `);
    }
    let source = object as Record<string, unknown>;
    // The parameters say more about an estimator than its private state.
    if (typeof source.getParams === 'function') source = source.getParams() as Record<string, unknown>;
    const keys = Object.keys(source);
    return entries(
      keys.map(key => [`${IDENTIFIER.test(key) ? key : quote(key)}: `, () => source[key]] as const),
      keys.length, name ? `${name} ` : '',
    );
  }

  function visit(current: unknown): string {
    if (budget-- <= 0) return '...';
    switch (typeof current) {
      case 'string': return quote(current.length > MAX_STRING ? `${current.slice(0, MAX_STRING)}...` : current);
      case 'number': return formatNumber(current);
      case 'bigint': return `${current}n`;
      case 'function': return `[Function ${functionName(current) || '(anonymous)'}]`;
      case 'object': break;
      default: return String(current);
    }
    if (current === null) return 'null';
    if (ancestors.includes(current)) return '[Circular]';
    if (ancestors.length >= MAX_DEPTH) return Array.isArray(current) ? `[Array(${current.length})]` : '[Object]';
    ancestors.push(current);
    try {
      return visitObject(current);
    } finally {
      ancestors.pop();
    }
  }

  return visit(value);
}

/** The arguments of one console call as text. */
export function formatArguments(values: unknown[], options?: FormatOptions): string {
  const parts = values.map(value => {
    if (typeof value === 'string') return value;
    try {
      return formatValue(value, options);
    } catch {
      return '[This value cannot be printed]';
    }
  });
  // A value over several lines starts on its own line to keep its columns aligned.
  return parts.reduce((text, part, index) => index === 0 ? part : `${text}${part.includes('\n') ? '\n' : ' '}${part}`, '');
}
