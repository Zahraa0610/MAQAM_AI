import { describe, expect, it } from 'vitest'
import {
  BORDER, CX, CY, FIELD, FRAME, HALF_I, HALF_J, HEIGHT, LOOM_LINES, MEDALLION, MOTIF_CELLS, MOTIF_LINES, ORNAMENT, UNIT, WEAVE_STEPS, WIDTH,
  cellPath, linePath, quadrantCells, reflectedCells, reflectedRects,
} from './textile'

const layer = (name: string) => MOTIF_CELLS.find(l => l.name === name)!
const parse = (key: string) => key.split(',').map(Number) as [number, number]
const all = (name: string) => [...reflectedCells(layer(name))].map(parse)
const extent = (cells: [number, number][]) => ({
  minI: Math.min(...cells.map(c => c[0])), maxI: Math.max(...cells.map(c => c[0])),
  minJ: Math.min(...cells.map(c => c[1])), maxJ: Math.max(...cells.map(c => c[1])),
})

describe('textile geometry', () => {
  it('has one centre cell on an odd grid, with cell edges on multiples of the unit', () => {
    expect(WIDTH).toBe((2 * HALF_I + 1) * UNIT)
    expect(HEIGHT).toBe((2 * HALF_J + 1) * UNIT)
    expect([CX, CY]).toEqual([WIDTH / 2, HEIGHT / 2])
    expect((CX - UNIT / 2) % UNIT).toBe(0)
    expect((CY - UNIT / 2) % UNIT).toBe(0)
  })

  it('every layer is a quadrant drawing that reflects to an exactly symmetric whole', () => {
    for (const l of MOTIF_CELLS) {
      const cells = reflectedCells(l)
      expect(cells.size, l.name).toBeGreaterThan(0)
      for (const key of cells) {
        const [i, j] = parse(key)
        expect(cells.has(`${-i},${j}`), `${l.name} left/right at ${key}`).toBe(true)
        expect(cells.has(`${i},${-j}`), `${l.name} top/bottom at ${key}`).toBe(true)
      }
      for (const [i, j] of quadrantCells(l)) expect(i >= 0 && j >= 0).toBe(true)
    }
  })

  it('reflects the thin lines into a symmetric set with no overlapping pieces', () => {
    for (const l of [...MOTIF_LINES, ...LOOM_LINES]) {
      const rects = reflectedRects(l).map(r => r.join(','))
      expect(new Set(rects).size, l.name).toBe(rects.length)
      for (const [x, y, w, h] of reflectedRects(l)) {
        expect(rects, `${l.name} left/right`).toContain([-x - w, y, w, h].join(','))
        expect(rects, `${l.name} top/bottom`).toContain([x, -y - h, w, h].join(','))
      }
    }
  })

  it('keeps every shape on the grid', () => {
    // Cell paths only use half-cell coordinates and whole-cell lengths.
    for (const l of MOTIF_CELLS) for (const n of cellPath(l).match(/-?[\d.]+/g)!.map(Number)) expect(Math.abs(n * 2 % 1), l.name).toBe(0)
    // Thin lines are centred on grid lines (half-cell positions) and are all the same width.
    const widths = new Set<number>()
    for (const l of [...MOTIF_LINES, ...LOOM_LINES]) for (const [x, y, w, h] of l.rects) {
      const thin = Math.min(w, h)
      widths.add(thin)
      const centre = w < h ? x + w / 2 : y + h / 2
      expect((centre * 2) % 1, l.name).toBe(0)
      expect(centre % 1, l.name).toBe(.5)
    }
    expect(widths.size).toBe(1)
  })

  it('centres the medallion and gives it equal margins inside the field', () => {
    const medallion = all('medallion-copper')
    const ornaments = all('ornament-copper')
    const e = extent([...medallion, ...ornaments])
    expect(e.minI).toBe(-e.maxI)
    expect(e.minJ).toBe(-e.maxJ)
    expect(e.maxI).toBe(MEDALLION.arm)
    expect(FIELD.i - (e.maxI + .5)).toBe(FIELD.j - (e.maxJ + .5))
    // Each ring is a true diamond: its width equals its height and the steps are one cell.
    for (const name of ['medallion-sand', 'medallion-redwood', 'medallion-blue', 'medallion-core']) {
      const r = extent(all(name))
      expect(r.maxI, name).toBe(r.maxJ)
      for (let j = 0; j <= r.maxJ; j++) expect(Math.max(...all(name).filter(c => c[1] === j).map(c => c[0])), name).toBe(r.maxJ - j)
    }
  })

  it('uses identical top and bottom ornaments', () => {
    const cells = all('ornament-copper')
    const top = cells.filter(c => c[1] < 0).map(([i, j]) => `${i},${j + ORNAMENT.row}`).sort()
    const bottom = cells.filter(c => c[1] > 0).map(([i, j]) => `${i},${j - ORNAMENT.row}`).sort()
    expect(top).toEqual(bottom)
    expect(top).toContain('0,0')
  })

  it('spaces the border diamonds evenly and keeps them clear of the frame', () => {
    const cores = all('border-core').filter(c => c[0] > 0).map(c => c[1]).sort((a, b) => a - b)
    const gaps = new Set(cores.slice(1).map((j, k) => j - cores[k]))
    expect([...gaps]).toEqual([BORDER.period])
    expect(cores[0]).toBe(-cores[cores.length - 1])
    const outline = extent(all('border-outline'))
    expect(outline.maxI + .5).toBeLessThan(FRAME.i)
    expect(outline.maxJ + .5).toBeLessThan(FRAME.j)
    expect(BORDER.centre - BORDER.radius - .5).toBeGreaterThan(FIELD.i)
  })

  it('keeps equal outer margins and nothing outside the frame or viewBox', () => {
    expect(HALF_I + .5 - FRAME.i).toBe(HALF_J + .5 - FRAME.j)
    for (const l of MOTIF_CELLS) {
      const e = extent(all(l.name))
      expect(e.maxI + .5, l.name).toBeLessThan(FRAME.i)
      expect(e.maxJ + .5, l.name).toBeLessThan(FRAME.j)
    }
    for (const l of [...MOTIF_LINES, ...LOOM_LINES]) for (const [x, y, w, h] of l.rects) {
      expect(x + w).toBeLessThanOrEqual(HALF_I + .5)
      expect(y + h).toBeLessThanOrEqual(HALF_J + .5)
      expect(linePath(l)).not.toMatch(/NaN/)
    }
  })

  it('has enough reveal steps to weave the far corner and clear the weft band', () => {
    expect(WEAVE_STEPS).toBeGreaterThanOrEqual(2 * HALF_I + 2 * HALF_J + 4)
  })
})
