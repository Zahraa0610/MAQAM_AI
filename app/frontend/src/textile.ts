// Geometry for the woven textile illustration.
//
// Everything is built on one grid: a cell is UNIT × UNIT SVG units. The canvas is an
// odd number of cells in both directions, so there is a single centre cell and the
// textile's two axes of symmetry pass through the middle of it.
//
// Each layer is described only for one quadrant (i >= 0, j >= 0, in cells from the
// centre). reflectedCells() mirrors that quadrant across both axes (i -> -i, j -> -j),
// and every rendered path is generated from the reflected set, so the finished textile
// is symmetric by construction. Reflection happens in code rather than with
// scale(-1 1) copies so the copies don't overlap on the axes and leave anti-aliasing
// seams.

export const UNIT = 8
export const HALF_I = 32 // 65 columns
export const HALF_J = 36 // 73 rows
export const WIDTH = (2 * HALF_I + 1) * UNIT // 520
export const HEIGHT = (2 * HALF_J + 1) * UNIT // 584
export const CX = WIDTH / 2
export const CY = HEIGHT / 2

export const PALETTE = {
  martinique: '#323659',
  kashmir: '#5474A1',
  copper: '#B36633',
  redwood: '#5B1F11',
  sand: '#E7BA80',
} as const

// Layout, in cells from the centre. Grid lines sit at half-cell positions.
export const FRAME = { i: 30.5, j: 34.5 } // thin sand frame, 2 cells in from the edge
export const BORDER = { centre: 27, radius: 2, period: 7, reach: 30 } // side borders: 9 diamonds, centres 0, ±7 … ±28
export const FIELD = { i: 23.5, j: 31.5 } // inner field, edged by the band hairline
export const BAND_ROW = 33 // copper stripe above and below the field
export const HAIRLINE = 1 / UNIT // every thin line is exactly 1 SVG unit wide

export const MEDALLION = { copper: 15, sand: 12, redwood: 9, blue: 6, core: 3, arm: 17, stemEnd: 18 }
export const ORNAMENT = { row: 22, radius: 3, square: 2, core: 1 }

type CellTest = (i: number, j: number) => boolean
export interface CellLayer { name: string; color: string; cells: CellTest }
export interface LineLayer { name: string; color: string; rects: [x: number, y: number, w: number, h: number][] }

const diamond = (i: number, j: number) => i + j
const ornamentCopper: CellTest = (i, j) => { const dj = Math.abs(j - ORNAMENT.row); return i + dj <= ORNAMENT.radius || (i <= ORNAMENT.square && dj <= ORNAMENT.square) }
const ornamentSand: CellTest = (i, j) => i + Math.abs(j - ORNAMENT.row) <= ORNAMENT.core
const borderDistance = (i: number, j: number) => {
  const dj = ((j + BORDER.period / 2) % BORDER.period) - BORDER.period / 2
  return Math.abs(i - BORDER.centre) + Math.abs(dj)
}

// Paint order matters: each medallion ring is a solid diamond drawn over the larger one.
export const MOTIF_CELLS: CellLayer[] = [
  { name: 'medallion-copper', color: PALETTE.copper, cells: (i, j) =>
    diamond(i, j) <= MEDALLION.copper
    || (j <= 1 && i <= MEDALLION.arm) // side arms
    || (i <= 1 && j <= MEDALLION.stemEnd) }, // stems to the top and bottom ornaments
  { name: 'medallion-sand', color: PALETTE.sand, cells: (i, j) => diamond(i, j) <= MEDALLION.sand },
  { name: 'medallion-redwood', color: PALETTE.redwood, cells: (i, j) => diamond(i, j) <= MEDALLION.redwood },
  { name: 'medallion-blue', color: PALETTE.kashmir, cells: (i, j) => diamond(i, j) <= MEDALLION.blue },
  { name: 'medallion-core', color: PALETTE.sand, cells: (i, j) => diamond(i, j) <= MEDALLION.core },
  { name: 'medallion-cross', color: PALETTE.redwood, cells: (i, j) => (i === 0 && j <= 1) || (j === 0 && i <= 1) },
  { name: 'ornament-copper', color: PALETTE.copper, cells: ornamentCopper },
  { name: 'ornament-sand', color: PALETTE.sand, cells: ornamentSand },
  { name: 'ornament-threads', color: PALETTE.kashmir, cells: (i, j) => j === ORNAMENT.row && i >= 5 && i <= 20 },
  { name: 'side-dashes', color: PALETTE.kashmir, cells: (i, j) => (j === 12 && i >= 18 && i <= 22) || (j === 10 && i >= 20 && i <= 22) },
  { name: 'side-marks', color: PALETTE.sand, cells: (i, j) => j === 1 && i >= 20 && i <= 22 },
  { name: 'border-outline', color: PALETTE.sand, cells: (i, j) => j <= BORDER.reach && borderDistance(i, j) === BORDER.radius },
  { name: 'border-core', color: PALETTE.copper, cells: (i, j) => j <= BORDER.reach && borderDistance(i, j) === 0 },
  { name: 'band', color: PALETTE.copper, cells: (i, j) => j === BAND_ROW && i <= FIELD.i - .5 },
]

const h = HAIRLINE / 2
export const MOTIF_LINES: LineLayer[] = [
  { name: 'band-hairline', color: PALETTE.sand, rects: [[0, FIELD.j - h, FIELD.i, HAIRLINE]] },
]
// The loom frame is visible before weaving starts, so it is kept outside the reveal mask.
export const LOOM_LINES: LineLayer[] = [
  { name: 'frame', color: PALETTE.sand, rects: [[0, FRAME.j - h, FRAME.i + h, HAIRLINE], [FRAME.i - h, 0, HAIRLINE, FRAME.j + h]] },
]

/** Quadrant cells of a layer, as [i, j] pairs. */
export function quadrantCells(layer: CellLayer): [number, number][] {
  const cells: [number, number][] = []
  for (let j = 0; j <= HALF_J; j++) for (let i = 0; i <= HALF_I; i++) if (layer.cells(i, j)) cells.push([i, j])
  return cells
}

/** All cells of a layer after the three reflections, as "i,j" keys. */
export function reflectedCells(layer: CellLayer): Set<string> {
  const out = new Set<string>()
  for (const [i, j] of quadrantCells(layer)) for (const [a, b] of [[i, j], [-i, j], [i, -j], [-i, -j]]) out.add(`${a},${b}`)
  return out
}

/** One path per layer: horizontal runs of the reflected cells, in cell units around the centre cell. */
export function cellPath(layer: CellLayer): string {
  const cells = reflectedCells(layer)
  let d = ''
  for (let j = -HALF_J; j <= HALF_J; j++) {
    let start: number | null = null
    for (let i = -HALF_I; i <= HALF_I + 1; i++) {
      const on = i <= HALF_I && cells.has(`${i},${j}`)
      if (on && start === null) start = i
      if (!on && start !== null) { d += `M${start - .5} ${j - .5}h${i - start}v1h${start - i}z`; start = null }
    }
  }
  return d
}

/** Mirror quadrant rectangles [x, y, w, h] (x, y >= 0) across both axes, merging pieces that meet on an axis. */
export function reflectedRects(layer: LineLayer): [number, number, number, number][] {
  return layer.rects.flatMap(([x, y, w, h]) => {
    // A piece that starts on an axis becomes one rectangle spanning it; otherwise it gets a mirrored twin.
    const spans = (start: number, size: number): [number, number][] => start === 0 ? [[-size, 2 * size]] : [[start, size], [-start - size, size]]
    return spans(x, w).flatMap(([rx, rw]) => spans(y, h).map(([ry, rh]) => [rx, ry, rw, rh] as [number, number, number, number]))
  })
}

export const linePath = (layer: LineLayer) => reflectedRects(layer).map(([x, y, w, hh]) => `M${x} ${y}h${w}v${hh}h${-w}z`).join('')

// Reveal: a stepped diagonal edge that moves one cell per step, aligned to the grid.
// Cell edges fall on multiples of UNIT in SVG units (CX ± UNIT/2 is a multiple of UNIT).
export const WEAVE_STEPS = 2 * HALF_I + 2 * HALF_J + 4
export const WEAVE_REACH = WEAVE_STEPS * UNIT
const STAIR_CELLS = WEAVE_STEPS + 160
export const STAIRCASE = `M-4000 4000H${-STAIR_CELLS * UNIT}V${STAIR_CELLS * UNIT}${`h${UNIT}v-${UNIT}`.repeat(2 * STAIR_CELLS)}V-4000H-4000Z`
