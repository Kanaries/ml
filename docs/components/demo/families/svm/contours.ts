/** Flat coordinates [x0, y0, x1, y1, ...] in data units. A closed line repeats its first point. */
export type Line = number[];
export type Polygon = number[];
type Domain = readonly [number, number];

/** Values at the corners of a columns x rows grid: (columns + 1) * (rows + 1) numbers, lowest y first. */
export type Field = { xDomain: Domain; yDomain: Domain; columns: number; rows: number; values: number[] };

export function fieldPoints({ xDomain, yDomain, columns, rows }: Omit<Field, 'values'>): number[][] {
  return Array.from({ length: (columns + 1) * (rows + 1) }, (_, index) => [
    xDomain[0] + index % (columns + 1) / columns * (xDomain[1] - xDomain[0]),
    yDomain[0] + Math.floor(index / (columns + 1)) / rows * (yDomain[1] - yDomain[0]),
  ]);
}

/**
 * Marching squares. Every cell contributes the segments where `level` crosses its edges, with
 * linear interpolation along the edge. Neighboring cells share edges, which joins the segments to lines.
 */
export function contour(field: Field, level: number): Line[] {
  const { columns, rows, values } = field;
  const points = fieldPoints(field);
  const stride = columns + 1;
  const above = (corner: number) => values[corner] > level;
  // Edge 2k starts at corner k and goes right, edge 2k + 1 goes up.
  const links = new Map<number, number[]>();
  const link = (from: number, to: number) => {
    links.set(from, [...links.get(from) ?? [], to]);
    links.set(to, [...links.get(to) ?? [], from]);
  };
  for (let row = 0; row < rows; row++) {
    for (let column = 0; column < columns; column++) {
      const corner = row * stride + column;
      const bottom = 2 * corner;
      const left = bottom + 1;
      const right = 2 * (corner + 1) + 1;
      const top = 2 * (corner + stride);
      const [a, b, c, d] = [above(corner), above(corner + 1), above(corner + stride + 1), above(corner + stride)];
      const crossed = [a !== b && bottom, b !== c && right, c !== d && top, d !== a && left].filter(edge => edge !== false);
      if (crossed.length === 2) link(crossed[0], crossed[1]);
      if (crossed.length === 4) {
        // Saddle: the value in the middle of the cell decides which corners belong together.
        const middle = (values[corner] + values[corner + 1] + values[corner + stride] + values[corner + stride + 1]) / 4 > level;
        if (middle === a) { link(bottom, right); link(top, left); } else { link(bottom, left); link(top, right); }
      }
    }
  }

  const point = (edge: number) => {
    const from = edge >> 1;
    const to = edge % 2 ? from + stride : from + 1;
    const share = (level - values[from]) / (values[to] - values[from]);
    return [0, 1].map(axis => points[from][axis] + share * (points[to][axis] - points[from][axis]));
  };
  const lines: Line[] = [];
  const used = new Set<number>();
  function trace(start: number) {
    const line = point(start);
    used.add(start);
    let edge = start;
    for (;;) {
      const next = links.get(edge)!.find(candidate => !used.has(candidate));
      if (next === undefined) break;
      line.push(...point(next));
      used.add(next);
      edge = next;
    }
    if (links.get(start)!.length === 2 && links.get(edge)!.includes(start)) line.push(...point(start));
    lines.push(line);
  }
  // Lines that end at the border first, then the closed ones.
  for (const [edge, next] of links) if (next.length === 1 && !used.has(edge)) trace(edge);
  for (const edge of links.keys()) if (!used.has(edge)) trace(edge);
  return lines;
}

/** Polygons that cover the area above `level`. They use the same interpolation as `contour`. */
export function areaAbove(field: Field, level: number): Polygon[] {
  const { columns, rows, values } = field;
  const points = fieldPoints(field);
  const stride = columns + 1;
  const polygons: Polygon[] = [];
  for (let row = 0; row < rows; row++) {
    // Neighboring cells that lie completely above the level become one rectangle.
    let start = -1;
    for (let column = 0; column <= columns; column++) {
      const corner = row * stride + column;
      const corners = [corner, corner + 1, corner + stride + 1, corner + stride];
      const count = column < columns ? corners.filter(index => values[index] > level).length : 0;
      if (count === 4) {
        if (start < 0) start = corner;
        continue;
      }
      if (start >= 0) polygons.push([start, corner, corner + stride, start + stride].flatMap(index => points[index]));
      start = -1;
      if (!count) continue;
      polygons.push(corners.flatMap((from, side) => {
        const to = corners[(side + 1) % 4];
        const inside = values[from] > level;
        const own = inside ? points[from] : [];
        if (inside === values[to] > level) return own;
        const share = (level - values[from]) / (values[to] - values[from]);
        return [...own, ...[0, 1].map(axis => points[from][axis] + share * (points[to][axis] - points[from][axis]))];
      }));
    }
  }
  return polygons;
}
