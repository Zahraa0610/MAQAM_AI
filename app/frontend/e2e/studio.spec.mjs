import { expect, test } from '@playwright/test'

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
  page.on('request', request => { if (request.method() === 'POST') posts++ })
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
  const pace = page.getByLabel('Match my melody’s pace')
  await expect(pace).toBeChecked()
  const readout = page.locator('.pace-readout')
  await expect(readout).toContainText('Your melody 2.0 notes/s')
  const matchedText = await readout.textContent()
  await pace.uncheck()
  await expect(readout).toContainText('model’s own timing')
  expect(await readout.textContent()).not.toBe(matchedText)
  await pace.check()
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
