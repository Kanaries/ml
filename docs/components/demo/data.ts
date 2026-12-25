/** Seeded sampling for demo engines. The same seed gives the same data in Node.js and in every browser. */
export type Random = () => number;

export function createRandom(seed: number): Random {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

/** One draw from the standard normal distribution. */
export function normal(random: Random) {
  return Math.sqrt(-2 * Math.log(Math.max(random(), 1e-12))) * Math.cos(2 * Math.PI * random());
}

export function clamp(value: number, low: number, high: number) {
  return Math.max(low, Math.min(high, value));
}

/** Cell centers of a rows x columns grid, top row first, as [x, y] feature rows. */
export function gridPoints(xDomain: readonly [number, number], yDomain: readonly [number, number], columns: number, rows: number) {
  return Array.from({ length: columns * rows }, (_, index) => [
    xDomain[0] + (index % columns + 0.5) / columns * (xDomain[1] - xDomain[0]),
    yDomain[1] - (Math.floor(index / columns) + 0.5) / rows * (yDomain[1] - yDomain[0]),
  ]);
}
