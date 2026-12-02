import { expect, test } from '@playwright/test'
import { promises as fs } from 'node:fs'
import { createRequire } from 'node:module'

const { Midi } = createRequire(import.meta.url)('@tonejs/midi')

const midi = Buffer.from([
  0x4d, 0x54, 0x68, 0x64, 0, 0, 0, 6, 0, 0, 0, 1, 0, 96,
  0x4d, 0x54, 0x72, 0x6b, 0, 0, 0, 12,
  0, 0x90, 60, 90, 96, 0x80, 60, 0, 0, 0xff, 0x2f, 0,
])

function phrase(pitches) {
  // Format 0, 96 ticks per beat, default 120 bpm: each note lasts one beat (0.5 s).
  const events = pitches.flatMap(p => [0, 0x90, p, 90, 96, 0x80, p, 0])
  const track = [...events, 0, 0xff, 0x2f, 0]
  return Buffer.from([0x4d, 0x54, 0x68, 0x64, 0, 0, 0, 6, 0, 0, 0, 1, 0, 96,
    0x4d, 0x54, 0x72, 0x6b, 0, 0, track.length >> 8, track.length & 0xff, ...track])
}
const rast = phrase([60, 62, 64, 65, 67, 65, 64, 62, 60, 62, 64, 65, 67, 69, 67, 65, 64, 62, 60, 60])

test('landing, upload, real generation, playback controls and MIDI export', async ({ page }) => {
  const errors = []
  page.on('pageerror', error => errors.push(error.message))
  let posts = 0
  // Generation requests only: uploads also POST to /api/tonic for the tonic suggestion (no generation).
  page.on('request', request => { if (request.method() === 'POST' && request.url().endsWith('/api/continuations')) posts++ })
  await page.goto('/')
  await expect(page.getByRole('heading', { level: 1 })).toContainText('Every melody')
  await page.getByRole('link', { name: 'Enter the Studio' }).click()
  await expect(page.getByRole('heading', { level: 1 })).toContainText('A phrase.')
  await page.locator('#melody-file').setInputFiles({ name: 'my-phrase.mid', mimeType: 'audio/midi', buffer: midi })
  await expect(page.getByText('Ready to continue')).toBeVisible()
  await expect(page.getByRole('img', { name: /Original melody: 1 notes/ })).toBeVisible()
  await page.locator('#melody-file').setInputFiles({ name: 'rast-phrase.mid', mimeType: 'audio/midi', buffer: rast })
  await page.getByRole('radio', { name: /Bayati/ }).check()
  await expect(page.getByLabel('Tonic of your melody')).toHaveValue('2')
  await page.getByRole('radio', { name: /Rast/ }).check()
  await expect(page.getByLabel('Tonic of your melody')).toHaveValue('0')
  await page.getByLabel('Temperature').fill('0.8')
  await expect(page.locator('output')).toHaveText('0.8')
  await page.getByLabel('Length', { exact: true }).selectOption('16')
  await page.getByLabel('Threads', { exact: true }).selectOption('2')
  expect(posts).toBe(0)
  const generate = page.getByRole('button', { name: 'Generate continuations' })
  await expect(generate).toBeEnabled()
  await generate.click()
  await expect(page.getByRole('button', { name: /Thread 2/ })).toBeVisible({ timeout: 60000 })
  expect(posts).toBe(1)
  await expect(page.locator('.continuation-note').first()).toBeVisible()
  await expect(page.getByRole('img', { name: /Continuation: \d+ generated notes/ })).toBeVisible()
  await expect(page.getByRole('button', { name: 'Play melody and continuation' })).toBeEnabled()
  // The default LSTM follows the melody's tempo itself, so post-hoc pace matching starts off for it.
  const pace = page.getByLabel('Match my melody’s pace')
  await expect(pace).not.toBeChecked()
  const readout = page.locator('.pace-readout')
  await expect(readout).toContainText('Your melody 2.0 notes/s')
  await expect(readout).toContainText('model’s own timing')
  const ownText = await readout.textContent()
  await pace.check()
  await expect(readout).not.toContainText('model’s own timing')
  expect(await readout.textContent()).not.toBe(ownText)
  await pace.uncheck()
  await page.getByRole('button', { name: /Thread 2/ }).click()
  await expect(page.getByRole('heading', { name: 'Thread 2 of 2' })).toBeVisible()
  const download = page.waitForEvent('download')
  await page.getByRole('button', { name: 'Download thread 2 as MIDI' }).click()
  expect((await download).suggestedFilename()).toBe('rast-phrase_maqam-ai_2.mid')
  await expect(page.getByText(/What changed when your MIDI was read/)).toBeVisible()
  await page.getByRole('button', { name: 'Remove selected MIDI file' }).click()
  await expect(page.getByText('Your melody begins here.')).toBeVisible()
  expect(errors).toEqual([])
})

// ---------------------------------------------------------------- experimental maqam tuning

/** f0 (Hz) of a 16-bit mono WAV segment by autocorrelation with parabolic interpolation. */
function wavF0(buffer, fromS, toS, nominalHz) {
  const rate = buffer.readUInt32LE(24)
  const data = buffer.indexOf('data') + 8
  const sample = i => buffer.readInt16LE(data + i * 2)
  const a = Math.round(fromS * rate), b = Math.round(toS * rate)
  const r = lag => { let s = 0; for (let i = a; i + lag < b; i++) s += sample(i) * sample(i + lag); return s }
  const expected = rate / nominalHz
  let best = -Infinity, bestLag = 0
  for (let lag = Math.floor(expected * 0.9); lag <= Math.ceil(expected * 1.1); lag++) { const v = r(lag); if (v > best) { best = v; bestLag = lag } }
  const y0 = r(bestLag - 1), y2 = r(bestLag + 1)
  return rate / (bestLag + 0.5 * (y0 - y2) / (y0 - 2 * best + y2))
}

async function downloadBytes(page, buttonName) {
  const pending = page.waitForEvent('download')
  await page.getByRole('button', { name: buttonName }).click()
  const download = await pending
  return { name: download.suggestedFilename(), bytes: await fs.readFile(await download.path()) }
}

test('optional maqam tuning: default 12-TET, audible detune, pitch-bend MIDI and A/B comparison', async ({ page }) => {
  const errors = []
  page.on('pageerror', error => errors.push(error.message))
  await page.goto('/#/studio')
  await page.locator('#melody-file').setInputFiles({ name: 'rast-phrase.mid', mimeType: 'audio/midi', buffer: rast })
  await page.getByLabel('Length', { exact: true }).selectOption('16')
  await page.getByLabel('Threads', { exact: true }).selectOption('1')
  await page.getByRole('button', { name: 'Generate continuations' }).click()
  await expect(page.getByRole('button', { name: /Thread 1/ })).toBeVisible({ timeout: 60000 })

  // Default: standard 12-TET, no adjusted notes, untuned files.
  const toggle = page.getByLabel(/Maqam tuning/)
  await expect(toggle).not.toBeChecked()
  await expect(page.getByText('Off: standard 12-tone playback and export')).toBeVisible()
  await expect(page.locator('.tuned-note')).toHaveCount(0)
  const plainMidi = await downloadBytes(page, 'Download thread 1 as MIDI')
  expect(plainMidi.name).toBe('rast-phrase_maqam-ai_1.mid')
  const plain = new Midi(plainMidi.bytes)
  expect(plain.tracks.flatMap(t => t.pitchBends)).toHaveLength(0)
  const plainWav = await downloadBytes(page, 'Download thread 1 as WAV')

  // Switch on: clear experimental notice, adjusted notes drawn, tuned files.
  await toggle.check()
  await expect(page.locator('.studio-banner.tuning-on')).toContainText('not been reviewed by an Arabic music expert')
  await expect(page.locator('.studio-banner.tuning-on')).toContainText('E −46¢, B −50¢')
  await expect(page.locator('.tuned-note').first()).toBeVisible()
  await expect(page.locator('.written-key-ghost').first()).toBeAttached()
  await expect(page.locator('.tuning-readout')).toContainText(/\d+ adjusted pitches/)
  await expect(page.locator('.roll-caption')).toContainText('experimental maqam tuning')
  const tunedMidi = await downloadBytes(page, 'Download thread 1 as MIDI')
  expect(tunedMidi.name).toBe('rast-phrase_maqam-ai_1_maqam-tuning.mid')
  const tuned = new Midi(tunedMidi.bytes)
  const bends = tuned.tracks.flatMap(t => t.pitchBends.map(b => Math.round(b.value * 200)))   // value is normalised to ±1 of the ±2-semitone range
  expect(bends.filter(c => c !== 0).every(c => c === -46 || c === -50)).toBe(true)
  expect(bends).toContain(-46)                                   // the prompt's E notes
  for (const track of tuned.tracks.filter(t => t.notes.length)) {
    expect(track.controlChanges[6]?.[0]?.value * 127).toBeCloseTo(2, 5)   // RPN 0 data entry: ±2 semitones, explicit
  }
  const ons = m => m.tracks.flatMap(t => t.notes.map(n => `${n.time.toFixed(3)}:${n.midi}`)).sort()
  expect(ons(tuned)).toEqual(ons(plain))                         // identical notes and timing
  const tunedWav = await downloadBytes(page, 'Download thread 1 as WAV')
  expect(tunedWav.name).toBe('rast-phrase_maqam-ai_1_maqam-tuning.wav')
  // The third prompt note (E4, 1.0-1.5 s) must sound ~46 cents lower; the first (C4) must not move.
  const cents = (from, to, hz) => 1200 * Math.log2(wavF0(tunedWav.bytes, from, to, hz) / wavF0(plainWav.bytes, from, to, hz))
  expect(cents(1.05, 1.4, 329.63)).toBeGreaterThan(-49)
  expect(cents(1.05, 1.4, 329.63)).toBeLessThan(-43)
  expect(Math.abs(cents(0.05, 0.4, 261.63))).toBeLessThan(0.5)

  // A/B comparison plays the 12-tone version first, then the tuned one.
  await page.getByRole('button', { name: 'Compare 12-tone and maqam tuning' }).click()
  await expect(page.getByText('Comparison: 12-tone first')).toBeVisible()
  await page.getByRole('button', { name: 'Stop comparison' }).click()

  // Switching off restores the standard output.
  await toggle.uncheck()
  await expect(page.locator('.tuned-note')).toHaveCount(0)
  await expect(page.getByText(/switch on the experimental maqam tuning to hear half-flat notes/)).toBeVisible()
  expect((await downloadBytes(page, 'Download thread 1 as MIDI')).bytes.equals(plainMidi.bytes)).toBe(true)
  expect(errors).toEqual([])
})

test('tonic suggestion: pre-selects only on agreeing evidence, warns on conflicts and fourth/fifth, honours overrides', async ({ page }) => {
  const errors = []
  page.on('pageerror', error => errors.push(error.message))
  const tonic = page.getByLabel('Tonic of your melody')
  await page.goto('/#/studio')

  // Rast transposed to E, ending on E: both clues agree and contradict C, so E is pre-selected (with a caveat).
  const rastOnE = [60, 62, 64, 65, 67, 65, 64, 62, 60, 62, 64, 65, 67, 69, 67, 65, 64, 62, 60, 60].map(p => p + 4)
  await page.locator('#melody-file').setInputFiles({ name: 'rast-on-e.mid', mimeType: 'audio/midi', buffer: phrase(rastOnE) })
  await expect(tonic).toHaveValue('4')
  await expect(page.locator('.tonic-supported')).toContainText('selected for you')
  await expect(page.locator('.tonic-supported')).toContainText('fourth or fifth')

  // Manual override to C: a prominent warning before generation, explaining generation and tuning, with a fix.
  await tonic.selectOption('0')
  const warning = page.locator('.tonic-warning')
  await expect(warning).toBeVisible()
  await expect(warning).toHaveAttribute('role', 'alert')
  await expect(warning).toContainText('point to E, not C')
  await expect(warning).toContainText('maqam tuning')
  await expect(page.locator('#generation-note')).toHaveText('Check the tonic warning above before generating.')
  await page.waitForTimeout(500)
  await expect(tonic).toHaveValue('0')                     // the override is not overwritten by the analysis
  await warning.getByRole('button', { name: 'Use E' }).click()
  await expect(tonic).toHaveValue('4')
  await expect(page.locator('.tonic-warning')).toHaveCount(0)

  // Ends on the fifth (G) of a C profile: fourth/fifth ambiguity keeps C and says it is uncertain.
  const endsOnG = [60, 62, 64, 65, 67, 65, 64, 62, 60, 62, 64, 65, 67, 69, 67, 65, 64, 62, 65, 67]
  await page.locator('#melody-file').setInputFiles({ name: 'ends-on-g.mid', mimeType: 'audio/midi', buffer: phrase(endsOnG) })
  await expect(page.locator('.tonic-notice')).toContainText('fourth/fifth')
  await expect(tonic).toHaveValue('0')

  // Bayati transposed to E: E is pre-selected, and the experimental tuning lowers F♯ (its half-flat second).
  const bayatiOnE = [62, 64, 65, 67, 65, 64, 62, 60, 62, 64, 65, 67, 69, 67, 65, 64, 62, 60, 62, 62].map(p => p + 2)
  await page.locator('#melody-file').setInputFiles({ name: 'bayati-on-e.mid', mimeType: 'audio/midi', buffer: phrase(bayatiOnE) })
  await page.getByRole('radio', { name: /Bayati/ }).check()
  await expect(tonic).toHaveValue('4')
  await page.getByLabel('Length', { exact: true }).selectOption('16')
  await page.getByLabel('Threads', { exact: true }).selectOption('1')
  await page.getByRole('button', { name: 'Generate continuations' }).click()
  await expect(page.getByRole('button', { name: /Thread 1/ })).toBeVisible({ timeout: 60000 })
  await page.getByLabel(/Maqam tuning/).check()
  await expect(page.locator('.studio-banner.tuning-on')).toContainText('F♯ −50¢')
  expect(errors).toEqual([])
})

test('invalid files and offline API leave local preview usable and disable generation', async ({ page }) => {
  await page.route('**/api/**', route => route.abort())
  await page.goto('/#/studio')
  await page.locator('#melody-file').setInputFiles({ name: 'renamed.mid', mimeType: 'audio/midi', buffer: Buffer.alloc(40) })
  await expect(page.getByRole('alert')).toContainText('valid Standard MIDI header')
  await page.getByText('Studio readiness', { exact: false }).first().click()
  await expect(page.getByText(/The local API is not reachable/)).toBeVisible()
  await page.locator('#melody-file').setInputFiles({ name: 'local.mid', mimeType: 'audio/midi', buffer: rast })
  await expect(page.getByText('Ready to continue')).toBeVisible()
  await expect(page.getByRole('alert')).toHaveCount(0)
  await expect(page.getByRole('button', { name: 'Generate continuations' })).toBeDisabled()
  await expect(page.getByText(/generation is unavailable/)).toBeVisible()
})

test('server-side rejection is shown as a clear message', async ({ page }) => {
  await page.goto('/#/studio')
  await page.locator('#melody-file').setInputFiles({ name: 'short.mid', mimeType: 'audio/midi', buffer: phrase([60, 62, 64]) })
  await page.getByRole('button', { name: 'Generate continuations' }).click()
  await expect(page.getByRole('alert')).toContainText('At least 8 notes are needed', { timeout: 60000 })
})

test('live health and artifact status use the local API', async ({ page }) => {
  await page.goto('/#/studio')
  await page.locator('summary', { hasText: 'Studio readiness' }).click()
  await expect(page.getByText('Generation available', { exact: true })).toBeVisible()
  const response = await page.request.get('/api/studio/status')
  expect(response.ok()).toBeTruthy()
  const status = await response.json()
  expect(status.dataset).toBe('taqasim_v1')
  expect(status.capabilities.generation).toBe(true)
})

for (const width of [1440, 768, 390, 320]) {
  test(`responsive pages and keyboard access at ${width}px`, async ({ page }, testInfo) => {
    await page.setViewportSize({ width, height: 1000 })
    for (const url of ['/', '/#/studio']) {
      // A query change creates a fresh document; hash-only navigation preserves focus.
      await page.goto(url === '/' ? '/?view=landing' : '/?view=studio#/studio')
      await expect(page.getByRole('heading', { level: 1 })).toBeVisible()
      await page.evaluate(() => document.fonts.ready)
      expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true)
      await page.screenshot({ path: testInfo.outputPath(url === '/' ? 'landing.png' : 'studio.png'), fullPage: true })
      await page.keyboard.press('Tab')
      await expect(page.getByRole('link', { name: 'Skip to content' })).toBeFocused()
      await page.keyboard.press('Enter')
      await expect(page.getByRole('main')).toBeFocused()
      if (url.includes('studio')) await expect(page.getByRole('heading', { level: 1 })).toContainText('A phrase.')
    }
  })
}

test('textile renders centred, symmetric and inside its viewBox; reduced motion shows it finished', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await page.goto('/')
  const svg = page.locator('svg[data-textile]')
  await expect(svg).toBeVisible()
  const geometry = await svg.evaluate(el => {
    const [, , width, height] = el.getAttribute('viewBox').split(' ').map(Number)
    const groups = [...el.querySelectorAll('[data-grid]')].map(g => {
      const box = g.getBBox() // in cell units around the centre cell
      const m = g.transform.baseVal.consolidate().matrix
      return { box: { x: box.x, y: box.y, w: box.width, h: box.height }, cx: m.e, cy: m.f, unit: m.a }
    })
    const edge = getComputedStyle(el.querySelector('.weave-edge')).transform
    return { width, height, groups, edge }
  })
  for (const { box, cx, cy, unit } of geometry.groups) {
    expect(cx).toBe(geometry.width / 2)
    expect(cy).toBe(geometry.height / 2)
    expect(box.x + box.w / 2).toBeCloseTo(0, 6) // left/right symmetric
    expect(box.y + box.h / 2).toBeCloseTo(0, 6) // top/bottom symmetric
    expect(cx + box.x * unit).toBeGreaterThanOrEqual(0)
    expect(cy + box.y * unit).toBeGreaterThanOrEqual(0)
    expect(cx + (box.x + box.w) * unit).toBeLessThanOrEqual(geometry.width)
    expect(cy + (box.y + box.h) * unit).toBeLessThanOrEqual(geometry.height)
  }
  // With reduced motion the reveal mask rests fully open: the textile is complete immediately.
  expect(geometry.edge).toMatch(/matrix\(1, 0, 0, 1, \d{4}/)
})

test('optional expressive vibrato: off by default, same notes, pitch-bend automation in MIDI, independent of tuning', async ({ page }) => {
  const errors = []
  page.on('pageerror', error => errors.push(error.message))
  await page.goto('/#/studio')
  await page.locator('#melody-file').setInputFiles({ name: 'rast-phrase.mid', mimeType: 'audio/midi', buffer: rast })
  await page.getByLabel('Length', { exact: true }).selectOption('32')
  await page.getByLabel('Threads', { exact: true }).selectOption('1')
  await page.getByRole('button', { name: 'Generate continuations' }).click()
  await expect(page.getByRole('button', { name: /Thread 1/ })).toBeVisible({ timeout: 60000 })

  const vibrato = page.getByLabel(/Expressive vibrato/)
  await expect(vibrato).not.toBeChecked()
  await expect(page.getByText('Off: no pitch movement within notes')).toBeVisible()
  const plain = new Midi((await downloadBytes(page, 'Download thread 1 as MIDI')).bytes)

  await vibrato.check()
  const readout = page.locator('.expression-readout')
  await expect(readout).toContainText(/\d+ of \d+ continuation notes get vibrato/)
  await expect(readout).toContainText('Not reviewed by a musician')
  const ornamented = Number((await readout.textContent()).match(/(\d+) of/)[1])
  const file = await downloadBytes(page, 'Download thread 1 as MIDI')
  expect(file.name).toBe('rast-phrase_maqam-ai_1_vibrato.mid')
  const vib = new Midi(file.bytes)
  const ons = m => m.tracks.flatMap(t => t.notes.map(n => `${n.time.toFixed(3)}:${n.midi}`)).sort()
  expect(ons(vib)).toEqual(ons(plain))                            // identical notes and timing
  const bends = vib.tracks.flatMap(t => t.pitchBends.map(b => b.value * 200))
  if (ornamented > 0) expect(bends.filter(c => Math.abs(c) > 1).length).toBeGreaterThan(0)
  expect(bends.every(c => Math.abs(c) <= 200)).toBe(true)

  // Combined with tuning: both suffixes, both kinds of bend.
  await page.getByLabel(/Maqam tuning/).check()
  const both = await downloadBytes(page, 'Download thread 1 as MIDI')
  expect(both.name).toBe('rast-phrase_maqam-ai_1_maqam-tuning_vibrato.mid')
  expect(ons(new Midi(both.bytes))).toEqual(ons(plain))
  await expect(page.locator('.preview-label')).toContainText('vibrato (experimental)')

  await vibrato.uncheck()
  await page.getByLabel(/Maqam tuning/).uncheck()
  expect(ons(new Midi((await downloadBytes(page, 'Download thread 1 as MIDI')).bytes))).toEqual(ons(plain))
  expect(errors).toEqual([])
})

test('seekable player: play, pause, scrub, jump to the continuation, back and forward', async ({ page }) => {
  const errors = []
  page.on('pageerror', error => errors.push(error.message))
  await page.goto('/#/studio')
  await page.locator('#melody-file').setInputFiles({ name: 'rast-phrase.mid', mimeType: 'audio/midi', buffer: rast })
  await page.getByLabel('Length', { exact: true }).selectOption('16')
  await page.getByLabel('Threads', { exact: true }).selectOption('1')
  await page.getByRole('button', { name: 'Generate continuations' }).click()
  await expect(page.getByRole('button', { name: /Thread 1/ })).toBeVisible({ timeout: 60000 })

  const slider = page.getByRole('slider', { name: 'Playback position' })
  await expect(slider).toHaveValue('0')
  await expect(page.locator('.transport-status')).toContainText('continuation starts at 0:10.0')   // 20 notes × 0.5 s
  await expect(page.locator('.continuation-marker')).toBeVisible()

  await page.getByRole('button', { name: 'Play melody and continuation' }).click()
  await expect(page.getByRole('button', { name: 'Pause playback' })).toBeVisible()
  await page.waitForTimeout(700)
  await page.getByRole('button', { name: 'Pause playback' }).click()
  const paused = Number(await slider.inputValue())
  expect(paused).toBeGreaterThan(0.2)
  await expect(page.locator('.transport-status')).toContainText('Paused at')
  await page.waitForTimeout(400)
  expect(Number(await slider.inputValue())).toBe(paused)                 // stays put while paused

  await page.getByRole('button', { name: 'Jump to the start of the continuation' }).click()
  await expect(slider).toHaveValue('10')
  await expect(page.locator('.transport-status')).toContainText('in the continuation')
  await page.getByRole('button', { name: 'Back 2 seconds' }).click()
  await expect(slider).toHaveValue('8')
  await page.getByRole('button', { name: 'Forward 2 seconds' }).click()
  await page.getByRole('button', { name: 'Forward 2 seconds' }).click()
  await expect(slider).toHaveValue('12')
  await slider.fill('4')
  await expect(slider).toHaveValue('4')
  await expect(page.locator('.playhead')).toBeAttached()

  // Changing the thread settings resets the player to the beginning.
  await page.getByLabel(/Maqam tuning/).check()
  await expect(slider).toHaveValue('0')
  expect(errors).toEqual([])
})
